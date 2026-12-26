"""Configurable U-Net (Ronneberger et al., 2015) for binary forest segmentation.

No ImageNet encoder is used: pretrained RGB weights are incompatible with the 8-channel
multispectral input, so the network is trained from scratch (and is UNTRAINED until a real
training run produces a checkpoint).
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """U-Net with ``depth`` down-sampling stages; outputs one logit channel (forest)."""

    def __init__(self, in_channels: int, base_channels: int = 16, depth: int = 4,
                 dropout: float = 0.0, out_channels: int = 1) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.in_channels, self.depth = in_channels, depth
        chs = [base_channels * 2 ** i for i in range(depth + 1)]
        self.encoders = nn.ModuleList(
            [ConvBlock(in_channels if i == 0 else chs[i - 1], chs[i]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(chs[depth - 1], chs[depth], dropout)
        self.ups = nn.ModuleList([nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth))])
        self.decoders = nn.ModuleList([ConvBlock(chs[i] * 2, chs[i], dropout) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], out_channels, 1)

    @property
    def divisor(self) -> int:
        return 2 ** self.depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected input (B,{self.in_channels},H,W), got {tuple(x.shape)}")
        if x.shape[2] % self.divisor or x.shape[3] % self.divisor:
            raise ValueError(f"H and W must be divisible by {self.divisor}, got {tuple(x.shape[2:])}")
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec in zip(self.ups, self.decoders):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)


def build_model(unet_cfg: dict, in_channels: int) -> UNet:
    return UNet(in_channels=in_channels, base_channels=int(unet_cfg["base_channels"]),
                depth=int(unet_cfg["depth"]), dropout=float(unet_cfg.get("dropout", 0.0)))
