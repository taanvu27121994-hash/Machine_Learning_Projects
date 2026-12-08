"""CornerNet: ResNet18 + light FPN decoder -> four corner heatmaps (stride 4)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class CornerNet(nn.Module):
    """Full-conv corner detector. Input (B,3,H,W), output (B,4,h/4,w/4) logits."""

    def __init__(self, pretrained: bool = True, num_corners: int = 4):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        bb = models.resnet18(weights=weights)
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)  # stride 4
        self.layer1, self.layer2 = bb.layer1, bb.layer2
        self.layer3, self.layer4 = bb.layer3, bb.layer4
        self.reduce4 = ConvBlock(512, 256)
        self.reduce3 = ConvBlock(256 + 128, 128)   # up(reduce4) + c2
        self.reduce2 = ConvBlock(128 + 64, 64)     # up(reduce3) + c1
        self.reduce1 = ConvBlock(64 + 64, 64)
        self.head = nn.Conv2d(64, num_corners, 1)
        nn.init.zeros_(self.head.bias)
        # Start with low-confidence heatmaps; the network learns to raise peaks.
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c1 = self.layer1(self.stem(x))       # stride 4
        c2 = self.layer2(c1)                 # stride 8
        c3 = self.layer3(c2)                 # stride 16
        c4 = self.layer4(c3)                 # stride 32
        u = self.reduce4(F.interpolate(c4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        u = self.reduce3(torch.cat([F.interpolate(u, size=c2.shape[-2:], mode="bilinear",
                                                 align_corners=False), c2], dim=1))
        u = self.reduce2(torch.cat([F.interpolate(u, size=c1.shape[-2:], mode="bilinear",
                                                 align_corners=False), c1], dim=1))
        u = self.reduce1(torch.cat([u, c1], dim=1))
        return self.head(u)


def soft_argmax(logits: torch.Tensor, radius: int = 3):
    """logits (B,K,h,w) -> coords (B,K,2) in heatmap-cell units + peak prob (B,K).

    The expectation is taken only inside a (2r+1)^2 window around the peak.
    Normalising over the whole heatmap lets the uniform background mass drag
    the coordinate toward the image centre (~100 px bias even for sharp peaks).
    """
    b, k, h, w = logits.shape
    flat = logits.reshape(b, k, -1)
    peak, idx = flat.max(-1)                       # peak logit + flat index
    jx = (idx % w).to(logits.dtype)
    jy = torch.div(idx, w, rounding_mode="floor").to(logits.dtype)
    xs = torch.arange(w, dtype=logits.dtype, device=logits.device).view(1, 1, 1, w)
    ys = torch.arange(h, dtype=logits.dtype, device=logits.device).view(1, 1, h, 1)
    mask = ((xs - jx[..., None, None]).abs() <= radius) & \
           ((ys - jy[..., None, None]).abs() <= radius)
    e = torch.exp(logits - peak[..., None, None]) * mask.to(logits.dtype)
    denom = e.sum(dim=(2, 3)).clamp_min(1e-12)
    gx = (e * xs).sum(dim=(2, 3)) / denom
    gy = (e * ys).sum(dim=(2, 3)) / denom
    # Local peak probability: 1 / sum(exp(logit - peak)) inside the window.
    # Sharp isolated peaks give larger values; flat/flipped heatmaps give tiny ones.
    conf = 1.0 / denom
    return torch.stack([gx, gy], dim=-1), conf


def focal_bce(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    pos = target
    neg = 1.0 - target
    loss = -(pos * (1.0 - p).pow(gamma) * torch.log(p.clamp_min(1e-6))
             + neg * p.pow(gamma) * torch.log((1.0 - p).clamp_min(1e-6)))
    n = target.shape[0] * target.shape[1]
    return loss.sum() / max(n, 1)
