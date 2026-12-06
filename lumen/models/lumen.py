"""LUMEN: LUng sound Multi-resolution ENcoder.

    waveform [B, 1, T]
        -> Denoising U-Net (optional) -> RMS re-normalisation
        -> one Kaldi log-mel spectrogram per view (different windows)
        -> shared AST encoder (per-view patch stride / projection /
           position embedding)
        -> per-view tail with attentive statistics pooling
        -> concatenation -> MLP head -> logits [B, num_classes]

Continuous adventitious sounds (wheeze, rhonchi, stridor) are narrow in
frequency and long in time, discontinuous ones (crackles) are short
broadband bursts. The three default views trade time resolution against
frequency resolution accordingly:

    view        window   patch stride (f x t)   token grid (f x t)
    tonal       128 ms   8 x 16                 15 x 64
    transient    32 ms   16 x 8                  8 x 127
    square       25 ms   16 x 16                 8 x 64   (AST default)
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .ast import ASTTrunk
from .dunet import DUNet
from .fbank import KaldiFbank
from .pooling import MultiViewClassifier

DEFAULT_VIEWS = ("tonal", "transient", "square")
VIEW_WINDOWS_MS = {"tonal": 128.0, "transient": 32.0, "square": 25.0}
VIEW_STRIDES = {"tonal": (8, 16), "transient": (16, 8), "square": (16, 16)}


@dataclass
class LumenConfig:
    """Architecture settings. The defaults are the published model."""

    num_classes: int = 5
    views: Tuple[str, ...] = DEFAULT_VIEWS
    # Analysis window (ms) and patch stride (frequency, time) per view.
    view_windows_ms: Dict[str, float] = field(
        default_factory=lambda: dict(VIEW_WINDOWS_MS))
    view_strides: Dict[str, Tuple[int, int]] = field(
        default_factory=lambda: dict(VIEW_STRIDES))
    # View tails and head.
    tail_dim: int = 128
    reduced_dim: int = 128
    dropout: float = 0.1
    # AST encoder.
    ast_pretrained: Optional[str] = None
    ast_grad_checkpoint: bool = False
    # Denoising U-Net.
    use_denoiser: bool = True
    dunet_channels: Tuple[int, ...] = (32, 64, 128, 256, 512)
    dunet_kernel: int = 3
    dunet_stride: int = 2
    dunet_dilations: Tuple[int, ...] = (1, 2, 8, 32)

    def __post_init__(self):
        self.views = tuple(self.views)
        if not self.views or len(set(self.views)) != len(self.views):
            raise ValueError("views must be non-empty and unique")
        for view in self.views:
            if view not in self.view_windows_ms:
                raise ValueError(f"no analysis window for view '{view}'")
            if view not in self.view_strides:
                raise ValueError(f"no patch stride for view '{view}'")


class LUMEN(nn.Module):
    """Denoiser + multi-resolution AST classifier.

    ``forward`` returns ``(denoised waveform, logits)``. The denoised
    waveform is ``None`` when the model is built without the denoiser.
    """

    def __init__(self, config: Optional[LumenConfig] = None):
        super().__init__()
        self.config = config = config or LumenConfig()
        self.views = config.views
        self.dunet = None
        if config.use_denoiser:
            self.dunet = DUNet(channels=config.dunet_channels,
                               kernel=config.dunet_kernel,
                               stride=config.dunet_stride,
                               dilations=config.dunet_dilations)
        self.trunk = ASTTrunk(
            {view: config.view_strides[view] for view in self.views},
            pretrained=config.ast_pretrained,
            grad_checkpoint=config.ast_grad_checkpoint)
        self.view_frontends = nn.ModuleList([
            KaldiFbank(frame_length_ms=config.view_windows_ms[view],
                       target_frames=self.trunk.tdim)
            for view in self.views])
        # Each tail keeps every frequency row of its view's token grid.
        self.classifier = MultiViewClassifier(
            {view: self.trunk.view_grid_hw[view][0] for view in self.views},
            num_classes=config.num_classes, in_dim=self.trunk.embed_dim,
            dim=config.tail_dim, reduced_dim=config.reduced_dim,
            dropout=config.dropout)

    def denoise(self, x: torch.Tensor):
        """Return ``(denoised, classifier input)`` for a waveform batch.

        The classifier input is the denoised waveform rescaled to the
        RMS level of the input, so the denoiser cannot change the
        loudness seen by the spectrogram front-ends.
        """
        if self.dunet is None:
            return None, x
        x_hat = self.dunet(x)
        rms_in = x.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
        rms_hat = x_hat.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
        return x_hat, x_hat * (rms_in / rms_hat.clamp_min(1e-8))

    def extract_fbanks(self, x: torch.Tensor) -> List[torch.Tensor]:
        """One normalised log-mel ``[B, 1, 128, 1024]`` per view."""
        return [frontend(x) for frontend in self.view_frontends]

    def encode(self, x: torch.Tensor) -> List[torch.Tensor]:
        """One AST feature grid ``[B, 768, f, t]`` per view."""
        # Token counts differ between views, so the trunk runs once per
        # view instead of on a stacked batch.
        return [self.trunk(fbank, view)
                for view, fbank in zip(self.views, self.extract_fbanks(x))]

    def forward(self, x: torch.Tensor):
        x_hat, x_norm = self.denoise(x)
        return x_hat, self.classifier(self.encode(x_norm))
