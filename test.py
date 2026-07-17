"""
test.py
=======
End-to-end inference: raw underwater image -> Stage 1 -> Stage 2 -> outputs.

Usage
-----
    python test.py --image path/to/frame.jpg
    python test.py --image path/to/frame.jpg --skip-stage1     # input already enhanced
    python test.py --image path/to/frame.jpg --checkpoint checkpoints/latest.pt
    python test.py --image path/to/frame.jpg --stage1-dir /path/to/underwater_filter
    python test.py --image path/to/frame.jpg --bg-suppress 0.15

Outputs saved to `outputs/` (filenames use the input's stem):
    {stem}_00_original.png              raw input
    {stem}_01_stage1.png                Stage 1 enhanced
    {stem}_02_attention.png             predicted attention alpha (viridis)
    {stem}_03_probability.png           raw sigmoid probability (grayscale)
    {stem}_04_attention_alpha{1..4}.png attention-gate coefficients per depth
    {stem}_05_foreground_enhanced.png   final Stage 2 output
    {stem}_comparison.png               labelled side-by-side grid

Importable interface for a future Stage 3 (YOLO detector):

    from test import full_pipeline
    result = full_pipeline(bgr_image)             # BGR uint8 -> BGR uint8
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from typing import Optional

# Silence albumentations network chatter (dataset.py imports albumentations
# transitively via utils/pipeline usage).
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from model import AttentionUNet
from utils import (
    load_stage1,
    pad_to_multiple,
    bgr_to_tensor,
    apply_foreground_modulation,
    colourmap_gray,
    label_panel,
    make_comparison_grid,
)


# ============================================================================
# Model loading
# ============================================================================
def load_model(checkpoint_path: Path, device: torch.device) -> AttentionUNet:
    """Instantiate the model using hyperparameters saved in the checkpoint,
    then load its weights."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", {})
    model = AttentionUNet(
        in_channels  = cfg.get("in_channels",  config.IN_CHANNELS),
        out_channels = cfg.get("out_channels", config.OUT_CHANNELS),
        base_channels= cfg.get("base_channels", config.BASE_CHANNELS),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


# ============================================================================
# Core inference
# ============================================================================
@torch.no_grad()
def predict_attention(model: AttentionUNet, img_bgr: np.ndarray,
                      device: torch.device,
                      return_attention_gates: bool = False):
    """Run Stage 2 on a BGR uint8 image (arbitrary size).

    Returns
    -------
    alpha  : (H, W) float in [0, 1], cropped back to input resolution
    gates  : (only if return_attention_gates) dict of the four
             attention-gate coefficient arrays at their native resolutions
    """
    H, W = img_bgr.shape[:2]
    padded, _ = pad_to_multiple(img_bgr, config.TEST_SIZE_MULTIPLE)
    x = bgr_to_tensor(padded, device)

    if return_attention_gates:
        logits, gates = model(x, return_attention=True)
    else:
        logits = model(x)
        gates  = None

    alpha = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()[:H, :W]

    if return_attention_gates:
        gate_np = {k: v[0, 0].detach().cpu().numpy() for k, v in gates.items()}
        return alpha, gate_np
    return alpha


# ============================================================================
# Public integration API (used by future Stage 3 / YOLO)
# ============================================================================
def full_pipeline(img_bgr: np.ndarray,
                  model: Optional[AttentionUNet] = None,
                  checkpoint_path: Optional[Path] = None,
                  device: Optional[torch.device] = None,
                  stage1_dir: Optional[Path] = None,
                  skip_stage1: bool = False,
                  fg_gain: Optional[float] = None,
                  bg_suppress: Optional[float] = None) -> np.ndarray:
    """Complete pipeline on a BGR uint8 image -> BGR uint8 output,
    same resolution as the input.

    Intended for Stage 3 use:

        from test import full_pipeline
        img = cv2.imread("frame.jpg")
        enhanced = full_pipeline(img)
        detections = yolo(enhanced)

    Pass a pre-loaded `model` and explicit `device` in a hot loop to
    avoid reloading on every call.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stage1 = img_bgr if skip_stage1 else load_stage1(stage1_dir)(img_bgr)

    if model is None:
        if checkpoint_path is None:
            checkpoint_path = config.CHECKPOINTS_DIR / "best.pt"
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"no checkpoint at {checkpoint_path}. Train first or pass "
                f"an explicit checkpoint_path.")
        model = load_model(checkpoint_path, device)

    alpha = predict_attention(model, stage1, device)
    return apply_foreground_modulation(stage1, alpha, fg_gain, bg_suppress)


# ============================================================================
# Visualisation - full 6-panel grid
# ============================================================================
def build_visualisation(original: np.ndarray, stage1: np.ndarray,
                        alpha: np.ndarray, gates: dict,
                        final: np.ndarray) -> np.ndarray:
    """A 3x2 grid of labelled panels."""
    panels = {
        "original":            original,
        "stage 1 enhanced":    stage1,
        "attention alpha":     colourmap_gray(alpha),
        "probability (gray)":  cv2.cvtColor(
                                   (np.clip(alpha, 0, 1) * 255).astype(np.uint8),
                                   cv2.COLOR_GRAY2BGR),
        "attention gate 3":    colourmap_gray(
                                   cv2.resize(gates["alpha3"], (alpha.shape[1], alpha.shape[0])),
                                   cv2.COLORMAP_MAGMA),
        "foreground enhanced": final,
    }
    return make_comparison_grid(panels, cols=3)


def save_all_outputs(out_dir: Path, stem: str,
                     original: np.ndarray, stage1: np.ndarray,
                     alpha: np.ndarray, gates: dict,
                     final: np.ndarray) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{stem}_00_original.png"), original)
    cv2.imwrite(str(out_dir / f"{stem}_01_stage1.png"),   stage1)
    cv2.imwrite(str(out_dir / f"{stem}_02_attention.png"),
                colourmap_gray(alpha))
    cv2.imwrite(str(out_dir / f"{stem}_03_probability.png"),
                (np.clip(alpha, 0, 1) * 255).astype(np.uint8))
    H, W = original.shape[:2]
    for name, arr in gates.items():
        arr_up = cv2.resize(arr, (W, H), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(out_dir / f"{stem}_04_attention_{name}.png"),
                    colourmap_gray(arr_up, cv2.COLORMAP_MAGMA))
    cv2.imwrite(str(out_dir / f"{stem}_05_foreground_enhanced.png"), final)
    vis = build_visualisation(original, stage1, alpha, gates, final)
    cv2.imwrite(str(out_dir / f"{stem}_comparison.png"), vis)


def display_figure(original, stage1, alpha, final):
    """Optional interactive matplotlib preview."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB));  axes[0].set_title("original")
    axes[1].imshow(cv2.cvtColor(stage1,   cv2.COLOR_BGR2RGB));  axes[1].set_title("Stage 1")
    axes[2].imshow(alpha, cmap="viridis", vmin=0, vmax=1);       axes[2].set_title("attention alpha")
    axes[3].imshow(cv2.cvtColor(final,    cv2.COLOR_BGR2RGB));  axes[3].set_title("foreground enhanced")
    for ax in axes: ax.axis("off")
    plt.tight_layout()
    plt.show()


# ============================================================================
# CLI
# ============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Foreground enhancement inference (Stage 1 + Stage 2).",
    )
    p.add_argument("--image", "-i", required=True,
                   help="input image path (raw underwater unless --skip-stage1)")
    p.add_argument("--checkpoint", "-c",
                   default=str(config.CHECKPOINTS_DIR / "best.pt"),
                   help="Stage 2 checkpoint (default: checkpoints/best.pt)")
    p.add_argument("--output-dir", "-o", default=str(config.OUTPUTS_DIR))
    p.add_argument("--stage1-dir", default=None,
                   help="Stage 1 project location (default: sibling underwater_filter/)")
    p.add_argument("--skip-stage1", action="store_true",
                   help="input is already Stage-1-enhanced; skip Stage 1")
    p.add_argument("--fg-gain",     type=float, default=None)
    p.add_argument("--bg-suppress", type=float, default=None)
    p.add_argument("--no-display",  action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    img_path = Path(args.image)
    if not img_path.exists():
        print(f"error: image not found: {img_path}", file=sys.stderr)
        return 1
    original = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if original is None:
        print(f"error: could not decode {img_path}", file=sys.stderr)
        return 1
    print(f"loaded {img_path}  shape={original.shape}")

    # -------- Stage 1 --------
    if args.skip_stage1:
        print("skipping Stage 1 (input treated as Stage-1-enhanced)")
        stage1 = original
    else:
        print("running Stage 1 (adaptive underwater enhancement)...")
        try:
            stage1_enhance = load_stage1(Path(args.stage1_dir)
                                         if args.stage1_dir else None)
        except FileNotFoundError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        stage1 = stage1_enhance(original)
        print(f"  Stage 1 done. shape={stage1.shape}")

    # -------- Stage 2 --------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(f"error: checkpoint not found: {ckpt}", file=sys.stderr)
        print("hint: train first via 'python train.py'", file=sys.stderr)
        return 1

    model = load_model(ckpt, device)
    print(f"loaded Stage 2 model from {ckpt}")

    print("running Stage 2 (attention prediction)...")
    alpha, gates = predict_attention(model, stage1, device,
                                     return_attention_gates=True)
    final = apply_foreground_modulation(stage1, alpha,
                                        args.fg_gain, args.bg_suppress)
    print(f"  alpha mean={alpha.mean():.3f}   "
          f"fg-coverage (alpha>0.5)={(alpha > 0.5).mean():.1%}")

    # -------- save outputs --------
    out_dir = Path(args.output_dir)
    save_all_outputs(out_dir, img_path.stem,
                     original, stage1, alpha, gates, final)
    print(f"outputs -> {out_dir}")

    if not args.no_display:
        try:
            matplotlib.use("TkAgg")   # try interactive
            display_figure(original, stage1, alpha, final)
        except Exception as e:
            print(f"(display skipped: {e})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
