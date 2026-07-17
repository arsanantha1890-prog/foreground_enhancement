"""
losses.py
=========
Loss functions for supervised attention-map training.

Combined loss = w_bce * BCE + w_dice * Dice + w_edge * SobelEdgeL1

Each term is complementary:
    BCE   - well-calibrated per-pixel classification signal
    Dice  - robust to strong fg/bg pixel imbalance
    Edge  - forces sharp boundaries on the predicted attention map
            (critical because the map will be multiplied with the input;
            soft edges produce visible haloes in the enhanced image)

Weights come from config.py.
"""
from __future__ import annotations
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Dice loss (function form so it composes cleanly with other losses)
# ============================================================================

def dice_loss(pred: torch.Tensor, target: torch.Tensor,
              smooth: float = 1.0) -> torch.Tensor:
    """Soft Dice loss on probability tensors.

    Parameters
    ----------
    pred   : sigmoid probabilities, shape (B, 1, H, W), values in [0, 1]
    target : binary ground truth,    shape (B, 1, H, W), values in {0, 1}
    smooth : Laplace smoothing to keep the loss well-behaved when both
             pred and target are nearly empty (e.g. images with no
             foreground pixels at all).

    Dice = 2 * |P n T| / (|P| + |T|).  Loss = 1 - Dice.
    """
    pred   = pred.contiguous()
    target = target.contiguous()
    inter  = (pred * target).sum(dim=(2, 3))
    total  = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice   = (2.0 * inter + smooth) / (total + smooth)
    return 1.0 - dice.mean()


# ============================================================================
# Sobel edge loss
# ============================================================================

class SobelEdgeLoss(nn.Module):
    """L1 distance between Sobel gradient magnitudes of prediction and target.

    Encourages the predicted attention map to have sharp edges wherever
    the ground truth has sharp edges. This is essential for our
    downstream use: the map is multiplied with the input image, so a
    soft-edged map would create visible "halos" around objects in the
    enhanced output.
    """
    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1.0,  0.0,  1.0],
                           [-2.0,  0.0,  2.0],
                           [-1.0,  0.0,  1.0]]).view(1, 1, 3, 3)
        sy = sx.transpose(2, 3).clone()
        # Registered as buffers so they follow the module to GPU/half.
        self.register_buffer("sx", sx)
        self.register_buffer("sy", sy)

    def _grad_mag(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(x, self.sx, padding=1)
        gy = F.conv2d(x, self.sy, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._grad_mag(pred), self._grad_mag(target))


# ============================================================================
# Combined loss
# ============================================================================

class CombinedLoss(nn.Module):
    """BCE(logits) + w_dice * Dice(probs) + w_edge * SobelEdge(probs).

    Returns (scalar total, dict of component values). The dict is used by
    train.py for its per-epoch logging.
    """
    def __init__(self, w_bce: float = 1.0, w_dice: float = 1.0,
                 w_edge: float = 0.5):
        super().__init__()
        self.w_bce  = w_bce
        self.w_dice = w_dice
        self.w_edge = w_edge
        self.bce    = nn.BCEWithLogitsLoss()
        self.edge   = SobelEdgeLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor
                ) -> Tuple[torch.Tensor, Dict[str, float]]:
        probs   = torch.sigmoid(logits)
        l_bce   = self.bce(logits, target)
        l_dice  = dice_loss(probs, target)
        l_edge  = self.edge(probs, target)
        total   = self.w_bce * l_bce + self.w_dice * l_dice + self.w_edge * l_edge
        return total, {
            "bce":   float(l_bce.item()),
            "dice":  float(l_dice.item()),
            "edge":  float(l_edge.item()),
            "total": float(total.item()),
        }
