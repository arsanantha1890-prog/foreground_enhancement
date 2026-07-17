"""
model.py
========
Attention U-Net (Oktay et al., 2018) for foreground attention prediction.

The network takes a Stage-1-enhanced BGR image (as a normalised tensor)
and produces a single-channel attention map alpha in (0, 1). Higher
alpha = more foreground.

Architecture choice rationale
-----------------------------
See the README's "Why this architecture" section. Key mechanisms:

* U-Net skeleton: 4 downsampling encoder stages and 4 upsampling decoder
  stages, with skip connections between corresponding levels. Skip
  connections preserve high-resolution spatial information so the
  predicted attention map can have crisp boundaries.

* Attention gates on each skip: at every decoder stage, the incoming
  skip feature x is gated by a spatial attention coefficient computed
  from the deeper (more semantic) gating signal g. Regions the deep
  features consider irrelevant get suppressed *before* they enter the
  reconstruction, giving background pixels a much more explicit
  suppression signal than "just don't reinforce."

Reference
---------
Oktay, O. et al. (2018), "Attention U-Net: Learning Where to Look for
the Pancreas", MIDL. arXiv:1804.03999.

Parameters
----------
Default configuration (in_channels=3, out_channels=1, base_channels=32)
yields ~7.85 M trainable parameters. Adjust base_channels down for a
smaller/faster model.
"""
from __future__ import annotations
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Basic building blocks
# ============================================================================

class DoubleConv(nn.Module):
    """(Conv 3x3 -> BN -> ReLU) x 2  - standard U-Net double conv block."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate(nn.Module):
    """Attention gate from Oktay et al. 2018.

    Inputs:
        x : skip-connection features from the encoder,      (B, x_ch, H, W)
        g : gating signal from the decoder (deeper layer),  (B, g_ch, H', W')

    Returns:
        x_gated : x element-wise multiplied by learned alpha in (0, 1)
        alpha   : the attention coefficients (visualisable)

    Mechanism:
        f     = ReLU( W_x(x) + W_g(g) )       # additive attention
        alpha = sigmoid( psi(f) )             # per-pixel gate in (0, 1)
        return x * alpha
    """
    def __init__(self, x_ch: int, g_ch: int, inter_ch: int):
        super().__init__()
        self.W_x = nn.Sequential(
            nn.Conv2d(x_ch, inter_ch, 1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.W_g = nn.Sequential(
            nn.Conv2d(g_ch, inter_ch, 1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, g: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Align spatial resolution of the gating signal to x's resolution
        # in case g comes from a smaller feature map.
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="bilinear",
                              align_corners=False)
        f = self.relu(self.W_x(x) + self.W_g(g))
        alpha = self.psi(f)
        return x * alpha, alpha


# ============================================================================
# Attention U-Net
# ============================================================================

class AttentionUNet(nn.Module):
    """4-level Attention U-Net predicting a single-channel attention map."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1,
                 base_channels: int = 32):
        super().__init__()
        b = base_channels

        # -------- encoder --------
        self.enc1 = DoubleConv(in_channels, b)          # H     x W
        self.enc2 = DoubleConv(b,           b * 2)      # H/2   x W/2
        self.enc3 = DoubleConv(b * 2,       b * 4)      # H/4   x W/4
        self.enc4 = DoubleConv(b * 4,       b * 8)      # H/8   x W/8
        self.pool = nn.MaxPool2d(2)

        # -------- bottleneck --------
        self.bottleneck = DoubleConv(b * 8, b * 16)     # H/16  x W/16

        # -------- decoder with attention gates --------
        self.up4  = nn.ConvTranspose2d(b * 16, b * 8, 2, stride=2)
        self.att4 = AttentionGate(x_ch=b * 8, g_ch=b * 8, inter_ch=b * 4)
        self.dec4 = DoubleConv(b * 16, b * 8)

        self.up3  = nn.ConvTranspose2d(b * 8,  b * 4, 2, stride=2)
        self.att3 = AttentionGate(x_ch=b * 4, g_ch=b * 4, inter_ch=b * 2)
        self.dec3 = DoubleConv(b * 8,  b * 4)

        self.up2  = nn.ConvTranspose2d(b * 4,  b * 2, 2, stride=2)
        self.att2 = AttentionGate(x_ch=b * 2, g_ch=b * 2, inter_ch=b)
        self.dec2 = DoubleConv(b * 4,  b * 2)

        self.up1  = nn.ConvTranspose2d(b * 2,  b, 2, stride=2)
        self.att1 = AttentionGate(x_ch=b, g_ch=b, inter_ch=b // 2)
        self.dec1 = DoubleConv(b * 2, b)

        # -------- head --------
        self.head = nn.Conv2d(b, out_channels, 1)

        self._init_weights()

    def _init_weights(self):
        """He init for conv layers, standard for BatchNorm."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor,
                return_attention: bool = False):
        """Returns raw logits (apply sigmoid at inference).

        If return_attention=True, also returns a dict of the four
        attention-gate coefficients for visualisation.
        """
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))

        # Decoder with attention gates
        u4 = self.up4(b)
        a4, alpha4 = self.att4(e4, u4)
        d4 = self.dec4(torch.cat([u4, a4], dim=1))

        u3 = self.up3(d4)
        a3, alpha3 = self.att3(e3, u3)
        d3 = self.dec3(torch.cat([u3, a3], dim=1))

        u2 = self.up2(d3)
        a2, alpha2 = self.att2(e2, u2)
        d2 = self.dec2(torch.cat([u2, a2], dim=1))

        u1 = self.up1(d2)
        a1, alpha1 = self.att1(e1, u1)
        d1 = self.dec1(torch.cat([u1, a1], dim=1))

        logits = self.head(d1)

        if return_attention:
            return logits, {"alpha1": alpha1, "alpha2": alpha2,
                            "alpha3": alpha3, "alpha4": alpha4}
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
