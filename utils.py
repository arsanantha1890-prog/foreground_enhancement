"""
utils.py
========
Utility helpers used across dataset.py, train.py, and test.py.

Contents
--------
* Stage 1 loading with proper import isolation (Stage 1's config.py must
  not collide with our config.py during import).
* SUIM RGB mask -> binary foreground mask conversion.
* Image <-> tensor conversions.
* Foreground modulation formula.
* Visualisation helpers (attention heatmaps, comparison grids).
* Padding to a multiple of the network's downsampling factor.
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

import config


# ============================================================================
# Stage 1 loading (import isolation)
# ============================================================================
# Stage 1's filter.py does `from config import STAGES, PARAMS`. Since Stage 2
# has its own config.py, we must temporarily swap sys.modules so Stage 1's
# import resolves to its own config, not ours.
# ============================================================================

_STAGE1_CACHE: Dict[Path, callable] = {}


def load_stage1(stage1_dir: Optional[Path] = None):
    """Import Stage 1's `enhance` function from a sibling directory.

    Caches the resolved function per stage1_dir so repeated calls don't
    re-import. Uses sys.path + sys.modules manipulation to avoid a
    'config' name collision with our own config.py.
    """
    if stage1_dir is None:
        stage1_dir = config.STAGE1_DIR
    stage1_dir = Path(stage1_dir).resolve()

    if stage1_dir in _STAGE1_CACHE:
        return _STAGE1_CACHE[stage1_dir]

    if not (stage1_dir / "filter.py").exists():
        raise FileNotFoundError(
            f"Stage 1 not found at {stage1_dir}. Expected filter.py inside "
            f"a sibling directory 'underwater_filter/'. Pass --stage1-dir "
            f"to test.py if it lives elsewhere.")

    saved = {}
    for name in ("config", "filter"):
        if name in sys.modules:
            saved[name] = sys.modules[name]
            del sys.modules[name]

    sys.path.insert(0, str(stage1_dir))
    try:
        import filter as stage1_filter   # noqa: E402  (dynamic import)
        enhance_fn = stage1_filter.enhance
        # Preserve a reference under a distinct name so future imports
        # can find it without shadowing.
        sys.modules["stage1_filter"] = stage1_filter
    finally:
        try:  sys.path.remove(str(stage1_dir))
        except ValueError: pass
        for name in ("config", "filter"):
            sys.modules.pop(name, None)
        for name, mod in saved.items():
            sys.modules[name] = mod

    _STAGE1_CACHE[stage1_dir] = enhance_fn
    return enhance_fn


# ============================================================================
# SUIM RGB mask -> binary foreground mask
# ============================================================================

def suim_rgb_to_binary(mask_rgb: np.ndarray,
                       fg_classes: Tuple[str, ...] = config.FOREGROUND_CLASSES
                       ) -> np.ndarray:
    """Decode a SUIM RGB mask into a binary foreground mask.

    Parameters
    ----------
    mask_rgb   : (H, W, 3) uint8 array in *RGB* order.
    fg_classes : tuple of class codes to treat as foreground (see
                 config.SUIM_CLASS_COLORS for the full palette).

    Returns
    -------
    (H, W) uint8 array with values 0 (background) or 255 (foreground).

    Robustness: SUIM masks in practice contain some anti-aliased/JPEG
    pixels that don't exactly match the canonical class colours. We match
    with a small L1 tolerance so those pixels don't fall through to
    "unknown class".
    """
    H, W = mask_rgb.shape[:2]
    binary = np.zeros((H, W), dtype=np.uint8)
    m32 = mask_rgb.astype(np.int32)
    for code in fg_classes:
        colour = np.asarray(config.SUIM_CLASS_COLORS[code], dtype=np.int32)
        # L1 distance <= 30 counts as a match. Tolerant to JPEG artifacts.
        match = np.sum(np.abs(m32 - colour.reshape(1, 1, 3)), axis=-1) <= 30
        binary[match] = 255
    return binary


# ============================================================================
# Preprocessing / postprocessing
# ============================================================================

_MEAN = np.asarray(config.IMAGENET_MEAN, dtype=np.float32)
_STD  = np.asarray(config.IMAGENET_STD,  dtype=np.float32)


def pad_to_multiple(img: np.ndarray, m: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Pad H and W to the next multiple of m (needed by the 4-level U-Net).

    Returns
    -------
    (padded_image, (pad_h, pad_w)) so the caller can crop back.
    """
    h, w = img.shape[:2]
    ph = (m - h % m) % m
    pw = (m - w % m) % m
    if ph == 0 and pw == 0:
        return img, (0, 0)
    padded = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    return padded, (ph, pw)


def bgr_to_tensor(img_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    """BGR uint8 image -> normalised (1, 3, H, W) float tensor on device."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - _MEAN) / _STD
    t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).contiguous()
    return t.to(device, non_blocking=True)


# ============================================================================
# Foreground modulation
# ============================================================================

def apply_foreground_modulation(img_bgr: np.ndarray, alpha: np.ndarray,
                                fg_gain: Optional[float] = None,
                                bg_suppress: Optional[float] = None
                                ) -> np.ndarray:
    """final = img * (fg_gain * alpha + bg_suppress * (1 - alpha))

    Broadcasts alpha across the 3 colour channels, clips to [0, 255],
    and returns BGR uint8.

    Defaults from config: fg_gain=1.0 (foreground preserved), bg_suppress=0.30
    (background darkened to 30% of Stage-1 brightness).
    """
    if fg_gain     is None: fg_gain     = config.FG_GAIN
    if bg_suppress is None: bg_suppress = config.BG_SUPPRESS
    mult = alpha * fg_gain + (1.0 - alpha) * bg_suppress
    out = img_bgr.astype(np.float32) * mult[..., None]
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


# ============================================================================
# Visualisation
# ============================================================================

def colourmap_gray(gray: np.ndarray, cmap: int = cv2.COLORMAP_VIRIDIS
                   ) -> np.ndarray:
    """[0, 1] float array -> BGR uint8 colourmap image."""
    g = (np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8)
    return cv2.applyColorMap(g, cmap)


def label_panel(panel: np.ndarray, label: str) -> np.ndarray:
    """Attach a black label bar above `panel` (in-place style, returns
    a new BGR image)."""
    w = panel.shape[1]
    bar = np.zeros((28, w, 3), dtype=np.uint8)
    cv2.putText(bar, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, panel])


def make_comparison_grid(panels: Dict[str, np.ndarray],
                         cols: int = 2) -> np.ndarray:
    """Arrange labelled panels into a grid. All panels are resized to
    the reference (first) panel's size."""
    items = list(panels.items())
    ref_h, ref_w = next(iter(panels.values())).shape[:2]
    labelled = []
    for label, img in items:
        if img.shape[:2] != (ref_h, ref_w):
            img = cv2.resize(img, (ref_w, ref_h))
        labelled.append(label_panel(img, label))

    n_rows = (len(labelled) + cols - 1) // cols
    # Pad with black tiles to a full grid.
    tile_shape = labelled[0].shape
    while len(labelled) < n_rows * cols:
        labelled.append(np.zeros(tile_shape, dtype=np.uint8))

    rows = []
    for r in range(n_rows):
        rows.append(np.hstack(labelled[r * cols : (r + 1) * cols]))
    return np.vstack(rows)
