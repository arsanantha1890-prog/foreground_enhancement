"""
train.py
========
Train the Attention U-Net for supervised foreground attention prediction.

Usage
-----
    # standard training
    python train.py

    # override defaults
    python train.py --epochs 40 --batch-size 8 --lr 2e-4

    # resume an interrupted run
    python train.py --resume checkpoints/latest.pt

    # force CPU / disable mixed precision (debug)
    python train.py --no-amp

Outputs
-------
    checkpoints/latest.pt        full state after every epoch (resumable)
    checkpoints/best.pt          checkpoint with the lowest val loss
    outputs/training_curves.png  loss + IoU + LR plots
    outputs/history.json         raw per-epoch metrics
"""
from __future__ import annotations
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

# Silence albumentations network chatter (offline machines otherwise
# hit this once per dataset build).
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

import matplotlib
matplotlib.use("Agg")   # headless-safe
import matplotlib.pyplot as plt

import config
from model  import AttentionUNet, count_parameters
from losses import CombinedLoss
from dataset import build_datasets


# ---------------------------------------------------------------------------
# AMP compatibility shim
# ---------------------------------------------------------------------------
# torch >= 2.4 moved autocast/GradScaler to torch.amp with an explicit
# device argument. Older versions use torch.cuda.amp.
# ---------------------------------------------------------------------------
try:
    from torch.amp import autocast as _autocast, GradScaler as _GradScaler
    def make_scaler(enabled: bool):   return _GradScaler("cuda", enabled=enabled)
    def make_autocast(enabled: bool): return _autocast(device_type="cuda", enabled=enabled)
except ImportError:                       # torch < 2.4
    from torch.cuda.amp import autocast as _autocast, GradScaler as _GradScaler
    def make_scaler(enabled: bool):   return _GradScaler(enabled=enabled)
    def make_autocast(enabled: bool): return _autocast(enabled=enabled)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def iou_from_logits(logits: torch.Tensor, target: torch.Tensor,
                    threshold: float = 0.5) -> float:
    """Mean IoU across the batch at the given threshold."""
    pred = (torch.sigmoid(logits) > threshold).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - inter
    iou = (inter + 1e-6) / (union + 1e-6)
    return iou.mean().item()


# ---------------------------------------------------------------------------
# Epoch loops
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, scaler,
                    device, use_amp) -> dict:
    model.train()
    running = {"bce": 0.0, "dice": 0.0, "edge": 0.0, "total": 0.0}
    n = 0
    for imgs, masks in loader:
        imgs  = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with make_autocast(use_amp):
            logits = model(imgs)
            loss, components = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

        bs = imgs.size(0)
        for k in running: running[k] += components[k] * bs
        n += bs

    return {k: v / max(n, 1) for k, v in running.items()}


@torch.no_grad()
def validate(model, loader, criterion, device) -> dict:
    model.eval()
    total = 0.0
    total_iou = 0.0
    n = 0
    for imgs, masks in loader:
        imgs  = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(imgs)
        loss, _ = criterion(logits, masks)
        bs = imgs.size(0)
        total     += float(loss.item()) * bs
        total_iou += iou_from_logits(logits, masks) * bs
        n += bs
    return {"loss": total / max(n, 1), "iou": total_iou / max(n, 1)}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def save_curves(history: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"],   label="val")
    axes[0].set_title("total loss"); axes[0].set_xlabel("epoch")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history["val_iou"], color="tab:green")
    axes[1].set_title("validation IoU"); axes[1].set_xlabel("epoch")
    axes[1].grid(alpha=0.3)

    axes[2].plot(history["lr"], color="tab:orange")
    axes[2].set_title("learning rate"); axes[2].set_xlabel("epoch")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train Attention U-Net for foreground enhancement (SUIM).",
    )
    p.add_argument("--epochs",     type=int,   default=config.NUM_EPOCHS)
    p.add_argument("--batch-size", type=int,   default=config.BATCH_SIZE)
    p.add_argument("--lr",         type=float, default=config.LEARNING_RATE)
    p.add_argument("--workers",    type=int,   default=config.NUM_WORKERS)
    p.add_argument("--resume",     type=str,   default=None,
                   help="path to checkpoint to resume from")
    p.add_argument("--no-amp", action="store_true",
                   help="disable mixed precision (auto-off on CPU)")
    p.add_argument("--seed",       type=int,   default=config.SEED)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(args.seed)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = config.USE_AMP and (not args.no_amp) and (device.type == "cuda")
    print(f"device: {device}   AMP: {use_amp}")

    config.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- data ----------------
    train_ds, val_ds = build_datasets(img_size=config.IMG_SIZE)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers,
                              pin_memory=(device.type == "cuda"),
                              drop_last=True, persistent_workers=(args.workers > 0))
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers,
                              pin_memory=(device.type == "cuda"),
                              persistent_workers=(args.workers > 0))
    print(f"train samples: {len(train_ds)}    val samples: {len(val_ds)}")

    # ---------------- model / optim ----------------
    model = AttentionUNet(config.IN_CHANNELS, config.OUT_CHANNELS,
                          config.BASE_CHANNELS).to(device)
    print(f"model parameters: {count_parameters(model) / 1e6:.2f}M")

    criterion = CombinedLoss(config.LOSS_W_BCE, config.LOSS_W_DICE,
                             config.LOSS_W_EDGE).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr,
                      weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler    = make_scaler(use_amp)

    # ---------------- resume ----------------
    start_epoch = 0
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "val_iou": [], "lr": []}

    if args.resume:
        rp = Path(args.resume)
        if not rp.exists():
            print(f"error: resume path not found: {rp}", file=sys.stderr)
            return 1
        print(f"resuming from {rp}")
        ckpt = torch.load(rp, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        try:  scaler.load_state_dict(ckpt["scaler"])
        except Exception: pass
        start_epoch   = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history       = ckpt.get("history", history)
        print(f"resumed at epoch {start_epoch}, best_val_loss={best_val_loss:.4f}")

    # ---------------- training loop ----------------
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_stats = train_one_epoch(model, train_loader, optimizer,
                                      criterion, scaler, device, use_amp)
        val_stats   = validate(model, val_loader, criterion, device)
        scheduler.step()
        dt = time.time() - t0

        history["train_loss"].append(train_stats["total"])
        history["val_loss"].append(val_stats["loss"])
        history["val_iou"].append(val_stats["iou"])
        history["lr"].append(optimizer.param_groups[0]["lr"])

        print(
            f"[epoch {epoch+1:>3}/{args.epochs}] "
            f"train_loss={train_stats['total']:.4f} "
            f"(bce={train_stats['bce']:.3f} dice={train_stats['dice']:.3f} "
            f"edge={train_stats['edge']:.3f})  "
            f"val_loss={val_stats['loss']:.4f}  "
            f"val_iou={val_stats['iou']:.4f}  "
            f"time={dt:.1f}s"
        )

        state = {
            "epoch":     epoch,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler":    scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "history":   history,
            "config": {
                "in_channels":   config.IN_CHANNELS,
                "out_channels":  config.OUT_CHANNELS,
                "base_channels": config.BASE_CHANNELS,
                "img_size":      config.IMG_SIZE,
            },
        }
        torch.save(state, config.CHECKPOINTS_DIR / "latest.pt")

        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            state["best_val_loss"] = best_val_loss
            torch.save(state, config.CHECKPOINTS_DIR / "best.pt")
            print(f"  new best (val_loss={best_val_loss:.4f}) -> best.pt")

    save_curves(history, config.OUTPUTS_DIR / "training_curves.png")
    with open(config.OUTPUTS_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\ntraining complete. best val_loss = {best_val_loss:.4f}")
    print(f"curves  -> {config.OUTPUTS_DIR / 'training_curves.png'}")
    print(f"history -> {config.OUTPUTS_DIR / 'history.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
