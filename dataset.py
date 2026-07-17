"""
dataset.py
==========
SUIM data loading with automatic Stage 1 enhancement.

Every (image, RGB-mask) pair from SUIM is processed as follows:

    raw image           ->  Stage 1 enhance  ->  Stage-1-enhanced image
    SUIM RGB mask       ->  binary decoder  ->  {0, 255} foreground mask
                                                (using config.FOREGROUND_CLASSES)

    (image, mask)       ->  albumentations   ->  (tensor, tensor)

Caching
-------
Applying Stage 1 to every training image every epoch is expensive
(classical CV runs on CPU regardless of GPU availability). If
config.STAGE1_CACHE_DIR is set (default), the first epoch caches each
Stage-1-enhanced image to disk as PNG. Subsequent epochs load from the
cache in milliseconds. Set STAGE1_CACHE_DIR to None to disable caching.
"""
from __future__ import annotations
from pathlib import Path
from typing import Callable, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

import config
from utils import load_stage1, suim_rgb_to_binary


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(root: Path) -> List[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"directory not found: {root}")
    return sorted([p for p in root.iterdir()
                   if p.is_file() and p.suffix.lower() in IMG_EXTS])


def _find_mask(mask_dir: Path, stem: str) -> Path:
    """Locate the mask whose stem matches an image stem."""
    for ext in (".png", ".bmp", ".jpg", ".jpeg"):
        cand = mask_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no mask found for stem={stem!r} in {mask_dir}")


class SUIMForegroundDataset(Dataset):
    """SUIM dataset with automatic Stage 1 enhancement + binary mask decode.

    Parameters
    ----------
    image_dir : directory of raw SUIM images
    mask_dir  : directory of SUIM RGB masks (same stems as images)
    split     : 'train' or 'val' (only affects augmentation)
    img_size  : square resize resolution
    augment   : apply random augmentations (only meaningful for split=='train')
    cache_dir : if not None, cache Stage-1-enhanced images here (PNG). If
                the cached file exists we skip Stage 1 for that sample.
                Defaults to config.STAGE1_CACHE_DIR.
    stage1_dir: override for Stage 1 project location (default: config.STAGE1_DIR)
    """

    def __init__(self,
                 image_dir: Path,
                 mask_dir: Path,
                 split: str = "train",
                 img_size: int = config.IMG_SIZE,
                 augment: bool = True,
                 cache_dir: Path | None = "__default__",
                 stage1_dir: Path | None = None):
        self.image_dir  = Path(image_dir)
        self.mask_dir   = Path(mask_dir)
        self.image_paths = _list_images(self.image_dir)
        if not self.image_paths:
            raise FileNotFoundError(f"no images found in {self.image_dir}")

        # Pre-validate that every image has a mask on disk. Fail loudly
        # at construction time rather than one epoch in.
        for p in self.image_paths:
            _find_mask(self.mask_dir, p.stem)   # raises if not found

        # Stage 1 loaded lazily inside worker processes (avoids pickling
        # C extension objects across DataLoader workers).
        self._stage1_fn: Callable | None = None
        self._stage1_dir = stage1_dir

        # Cache dir handling
        if cache_dir == "__default__":
            cache_dir = config.STAGE1_CACHE_DIR
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.transform = self._build_transform(img_size,
                                               augment=(augment and split == "train"))

    # ---------------------------------------------------------------------
    @staticmethod
    def _build_transform(size: int, augment: bool) -> Callable:
        """Build an albumentations pipeline. When augment=False we only
        resize + normalise + tensorise."""
        norm = A.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
        if augment:
            return A.Compose([
                A.Resize(size, size, interpolation=cv2.INTER_LINEAR),
                A.HorizontalFlip(p=0.5),
                A.OneOf([
                    A.RandomBrightnessContrast(brightness_limit=0.2,
                                               contrast_limit=0.2, p=1.0),
                    A.HueSaturationValue(hue_shift_limit=10,
                                         sat_shift_limit=15,
                                         val_shift_limit=10, p=1.0),
                ], p=0.35),
                A.Affine(translate_percent=0.05, scale=(0.9, 1.1),
                         rotate=(-10, 10), interpolation=cv2.INTER_LINEAR,
                         mask_interpolation=cv2.INTER_NEAREST,
                         border_mode=cv2.BORDER_REFLECT_101, p=0.35),
                norm,
                ToTensorV2(),
            ])
        return A.Compose([
            A.Resize(size, size, interpolation=cv2.INTER_LINEAR),
            norm,
            ToTensorV2(),
        ])

    # ---------------------------------------------------------------------
    def _ensure_stage1(self) -> Callable:
        """Lazy Stage 1 loader; safe to call from worker processes."""
        if self._stage1_fn is None:
            self._stage1_fn = load_stage1(self._stage1_dir)
        return self._stage1_fn

    def _get_stage1_image(self, img_path: Path) -> np.ndarray:
        """Return the Stage-1-enhanced BGR image for `img_path`, using the
        disk cache if present. On cache miss the enhanced image is written
        for future epochs."""
        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{img_path.stem}.png"
            if cache_path.exists():
                cached = cv2.imread(str(cache_path), cv2.IMREAD_COLOR)
                if cached is not None:
                    return cached

        raw = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError(f"could not decode image {img_path}")
        stage1 = self._ensure_stage1()(raw)

        if self.cache_dir is not None:
            try:
                cv2.imwrite(str(self.cache_dir / f"{img_path.stem}.png"), stage1)
            except OSError:
                pass   # e.g. disk full; ignore, we still have the image
        return stage1

    # ---------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]

        # Stage 1 enhancement (cached).
        stage1_bgr = self._get_stage1_image(img_path)
        stage1_rgb = cv2.cvtColor(stage1_bgr, cv2.COLOR_BGR2RGB)

        # SUIM RGB mask -> binary foreground mask.
        mask_path = _find_mask(self.mask_dir, img_path.stem)
        mask_bgr = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
        if mask_bgr is None:
            raise ValueError(f"could not decode mask {mask_path}")
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)

        # SUIM ships with a handful of image/mask pairs at mismatched
        # resolutions. Resize the mask to match the image using NEAREST
        # interpolation so class colours aren't blended into new values.
        if mask_rgb.shape[:2] != stage1_rgb.shape[:2]:
            H, W = stage1_rgb.shape[:2]
            mask_rgb = cv2.resize(mask_rgb, (W, H),
                                  interpolation=cv2.INTER_NEAREST)

        mask_bin = suim_rgb_to_binary(mask_rgb, config.FOREGROUND_CLASSES)

        # albumentations wants float mask in [0, 1] to preserve interpolation.
        mask_f = mask_bin.astype(np.float32) / 255.0
        out = self.transform(image=stage1_rgb, mask=mask_f)
        img_t  = out["image"]                       # (3, H, W) float
        mask_t = out["mask"].unsqueeze(0).float()   # (1, H, W) float
        return img_t, mask_t


# ---------------------------------------------------------------------------
# Convenience: build both splits given config paths
# ---------------------------------------------------------------------------
def build_datasets(img_size: int = config.IMG_SIZE):
    train_ds = SUIMForegroundDataset(
        image_dir=config.TRAIN_IMAGE_DIR,
        mask_dir=config.TRAIN_MASK_DIR,
        split="train", img_size=img_size, augment=True,
    )
    val_ds = SUIMForegroundDataset(
        image_dir=config.VAL_IMAGE_DIR,
        mask_dir=config.VAL_MASK_DIR,
        split="val", img_size=img_size, augment=False,
    )
    return train_ds, val_ds
