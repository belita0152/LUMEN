"""View tails and classification head.

Each view owns a small tail that turns its AST feature grid
``[B, 768, f, t]`` into one vector:

    1x1 conv (768 -> dim) -> flatten the frequency axis into channels
    -> 1x1 conv (dim * f -> reduced_dim) -> residual temporal conv
    -> attentive statistics pooling over time

The pooled vectors of all views are concatenated and classified by an
MLP head.

Reference for the pooling: Desplanques et al., "ECAPA-TDNN"
(https://arxiv.org/abs/2005.07143), channel-dependent attentive
statistics pooling.
"""
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalPool(nn.Module):
    """Residual temporal convolution + attentive statistics pooling.

    Input ``[B, C, T]`` -> output ``[B, C]``. The attention gives every
    channel its own weights over time; the weighted mean and standard
    deviation are concatenated and projected back to ``C`` dimensions.
    """

    def __init__(self, dim: int):
        super().__init__()
        hidden = max(32, dim // 4)
        # Two depthwise-separable convolutions; the second is dilated.
        self.temporal = nn.Sequential(
            nn.Conv1d(dim, dim, 5, padding=2, groups=dim, bias=False),
            nn.Conv1d(dim, dim, 1, bias=False),
            nn.BatchNorm1d(dim),
            nn.SiLU(inplace=True),
            nn.Conv1d(dim, dim, 5, padding=4, dilation=2, groups=dim,
                      bias=False),
            nn.Conv1d(dim, dim, 1, bias=False),
            nn.BatchNorm1d(dim),
        )
        self.attention = nn.Sequential(
            nn.Conv1d(dim, hidden, 1),
            nn.Tanh(),
            nn.Conv1d(hidden, dim, 1),
        )
        self.projection = nn.Sequential(
            nn.Linear(dim * 2, dim, bias=False),
            nn.LayerNorm(dim),
            nn.SiLU(inplace=True),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.activation(x + self.temporal(x))
        # Statistics are computed in float32 for numerical stability.
        weight = torch.softmax(self.attention(h).float(), dim=-1)
        h32 = h.float()
        mean = (weight * h32).sum(dim=-1)
        second_moment = (weight * h32.square()).sum(dim=-1)
        std = (second_moment - mean.square()).clamp_min(1e-5).sqrt()
        return self.projection(torch.cat([mean, std], dim=1).to(h.dtype))


class ViewBranch(nn.Module):
    """Tail of one view: AST grid ``[B, D, f, t]`` -> vector ``[B, C]``.

    Args:
        in_dim: Channel count of the AST grid (768).
        dim: Channels after the first 1x1 convolution.
        freq_bins: Number of frequency rows kept (the grid height).
        reduced_dim: Channels after merging the frequency axis; also the
            output size.
    """

    def __init__(self, in_dim: int, dim: int, freq_bins: int,
                 reduced_dim: int):
        super().__init__()
        self.freq_bins = int(freq_bins)
        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )
        self.frequency_reduce = nn.Sequential(
            nn.Conv1d(dim * self.freq_bins, reduced_dim, kernel_size=1,
                      bias=False),
            nn.BatchNorm1d(reduced_dim),
            nn.SiLU(inplace=True),
        )
        self.pool = TemporalPool(reduced_dim)
        self.out_dim = reduced_dim

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        h = self.proj(grid)
        h = F.adaptive_avg_pool2d(h, (self.freq_bins, h.shape[-1]))
        h = h.flatten(1, 2)  # [B, dim * freq_bins, t]
        return self.pool(self.frequency_reduce(h))


class MultiViewClassifier(nn.Module):
    """One :class:`ViewBranch` per view, concatenation, MLP head."""

    def __init__(self, view_freq_bins: Mapping[str, int], num_classes: int,
                 in_dim: int = 768, dim: int = 128, reduced_dim: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        self.views = tuple(view_freq_bins)
        self.branches = nn.ModuleList([
            ViewBranch(in_dim, dim, view_freq_bins[view], reduced_dim)
            for view in self.views])
        self.head_input_dim = reduced_dim * len(self.branches)
        hidden = max(128, self.head_input_dim // 2)
        self.fc = nn.Sequential(
            nn.LayerNorm(self.head_input_dim),
            nn.Linear(self.head_input_dim, hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, grids) -> torch.Tensor:
        if len(grids) != len(self.branches):
            raise ValueError(
                f"expected {len(self.branches)} view grids, "
                f"got {len(grids)}")
        pooled = [branch(grid)
                  for branch, grid in zip(self.branches, grids)]
        return self.fc(torch.cat(pooled, dim=-1))
