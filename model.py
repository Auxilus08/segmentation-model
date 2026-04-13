"""
2D Multi-Class U-Net
====================
Standard encoder–decoder architecture with skip connections.
- Input:  (B, 1,   H, W)  — single-channel grayscale CT slice
- Output: (B, C,   H, W)  — raw logits for C classes (softmax applied in loss)
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two 3×3 convolutions each followed by BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    """Contracting path: conv-block → max-pool, repeated."""

    def __init__(self, channels: list[int]):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.blocks.append(ConvBlock(channels[i], channels[i + 1]))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        skip_connections: list[torch.Tensor] = []
        for block, pool in zip(self.blocks, self.pools):
            x = block(x)
            skip_connections.append(x)
            x = pool(x)
        return x, skip_connections


class Decoder(nn.Module):
    """Expanding path: up-conv → concat skip → conv-block."""

    def __init__(self, channels: list[int]):
        super().__init__()
        self.upconvs = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.upconvs.append(
                nn.ConvTranspose2d(channels[i], channels[i + 1], kernel_size=2, stride=2)
            )
            # After concatenation the channel dim doubles
            self.blocks.append(ConvBlock(channels[i + 1] * 2, channels[i + 1]))

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        for upconv, block, skip in zip(self.upconvs, self.blocks, reversed(skips)):
            x = upconv(x)
            # Handle size mismatches caused by odd input dimensions
            diff_h = skip.size(2) - x.size(2)
            diff_w = skip.size(3) - x.size(3)
            x = nn.functional.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                                       diff_h // 2, diff_h - diff_h // 2])
            x = torch.cat([skip, x], dim=1)
            x = block(x)
        return x


class UNet(nn.Module):
    """
    2D U-Net for multi-class segmentation.

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for grayscale CT).
    num_classes : int
        Number of output classes (4: background, GGO, consolidation, effusion).
    base_features : int
        Number of feature maps in the first encoder level (doubled each level).
    depth : int
        Number of encoder/decoder levels (excluding the bottleneck).
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        base_features: int = 64,
        depth: int = 4,
    ):
        super().__init__()
        # Build channel list:  [1, 64, 128, 256, 512]  (depth=4, base=64)
        enc_channels = [in_channels] + [base_features * (2 ** i) for i in range(depth)]
        # Bottleneck
        self.bottleneck = ConvBlock(enc_channels[-1], enc_channels[-1] * 2)
        # Decoder channels (reverse of encoder) starting from bottleneck
        dec_channels = [enc_channels[-1] * 2] + enc_channels[-1:0:-1]

        self.encoder = Encoder(enc_channels)
        self.decoder = Decoder(dec_channels)
        # 1×1 convolution to map final features → class logits
        self.head = nn.Conv2d(dec_channels[-1], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_enc, skips = self.encoder(x)
        x_bn = self.bottleneck(x_enc)
        x_dec = self.decoder(x_bn, skips)
        logits = self.head(x_dec)  # (B, num_classes, H, W)
        return logits
