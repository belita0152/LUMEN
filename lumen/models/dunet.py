"""Denoising U-Net (DUNet).

A 1-D U-Net that maps a noisy lung-sound waveform ``[B, 1, T]`` to a
denoised waveform of the same shape. It is trained jointly with the
classifier: background noise is mixed into the input and the network
is asked to reconstruct the clean recording.

Reference: Ronneberger et al., "U-Net: Convolutional Networks for
Biomedical Image Segmentation" (https://arxiv.org/abs/1505.04597).
"""
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv1D(nn.Module):
    """(Conv1d -> BatchNorm -> ReLU) x 2."""

    def __init__(self, in_channels, out_channels, kernel=3, dilation=1):
        super().__init__()
        padding = dilation * (kernel // 2)
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel, padding=padding,
                      dilation=dilation, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel, padding=padding,
                      dilation=dilation, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownBlock1D(nn.Module):
    """DoubleConv followed by max pooling; also returns the skip tensor."""

    def __init__(self, in_channels, out_channels, kernel=3, stride=2,
                 dilation=1):
        super().__init__()
        self.conv = DoubleConv1D(in_channels, out_channels, kernel,
                                 dilation=dilation)
        self.pool = nn.MaxPool1d(stride)

    def forward(self, x):
        skip = self.conv(x)
        return self.pool(skip), skip


class UpBlock1D(nn.Module):
    """Transposed conv -> concatenate the skip tensor -> DoubleConv."""

    def __init__(self, in_channels, skip_channels, out_channels, kernel=3,
                 stride=2):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_channels, in_channels // 2,
                                     kernel_size=stride, stride=stride)
        self.conv = DoubleConv1D(in_channels // 2 + skip_channels,
                                 out_channels, kernel)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(x, size=skip.shape[-1], mode="linear",
                              align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class DUNet(nn.Module):
    """1-D U-Net with four down/up stages and dilated encoder convolutions.

    Args:
        in_channels: Number of waveform channels (1 for mono audio).
        channels: ``[enc1, enc2, enc3, enc4, bottleneck]`` widths.
        kernel: Convolution kernel size.
        stride: Down/up-sampling factor of every stage.
        dilations: Dilation of the four encoder stages. The bottleneck
            reuses the last value.
    """

    def __init__(self, in_channels: int = 1,
                 channels: Sequence[int] = (32, 64, 128, 256, 512),
                 kernel: int = 3, stride: int = 2,
                 dilations: Sequence[int] = (1, 2, 8, 32)):
        super().__init__()
        if len(channels) != 5:
            raise ValueError(
                "channels must be [enc1, enc2, enc3, enc4, bottleneck], "
                f"got {tuple(channels)}")
        if len(dilations) != 4:
            raise ValueError(
                f"dilations needs four values, got {tuple(dilations)}")
        encoder_channels, bottleneck_channels = channels[:4], channels[4]

        down_blocks, previous = [], in_channels
        for width, dilation in zip(encoder_channels, dilations):
            down_blocks.append(
                DownBlock1D(previous, width, kernel, stride, dilation))
            previous = width
        self.down_blocks = nn.ModuleList(down_blocks)
        self.bottleneck = DoubleConv1D(previous, bottleneck_channels, kernel,
                                       dilation=dilations[-1])

        # Decoder stage i receives the skip of encoder stage (3 - i).
        skip_channels = list(encoder_channels[::-1])
        out_channels = skip_channels[1:] + [encoder_channels[0]]
        up_blocks, previous = [], bottleneck_channels
        for skip_width, out_width in zip(skip_channels, out_channels):
            up_blocks.append(
                UpBlock1D(previous, skip_width, out_width, kernel, stride))
            previous = out_width
        self.up_blocks = nn.ModuleList(up_blocks)
        self.final_conv = nn.Conv1d(encoder_channels[0], in_channels,
                                    kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"expected [B, C, T], got {tuple(x.shape)}")
        skips, h = [], x
        for block in self.down_blocks:
            h, skip = block(h)
            skips.append(skip)
        h = self.bottleneck(h)
        for block, skip in zip(self.up_blocks, reversed(skips)):
            h = block(h, skip)
        out = self.final_conv(h)
        if out.shape[-1] != x.shape[-1]:
            out = F.interpolate(out, size=x.shape[-1], mode="linear",
                                align_corners=False)
        # Rescale the sigmoid output to the signed waveform range [-1, 1].
        return 2.0 * torch.sigmoid(out) - 1.0
