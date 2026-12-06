"""Training objective: classification + denoising reconstruction."""
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000
# STFT sizes of the reconstruction loss (full band / band-limited).
FULL_BAND_STFT_FFTS = (256, 512, 1024)
BAND_LIMITED_STFT_FFTS = (256, 1024, 2048)


def multi_res_stft_loss(estimate: torch.Tensor, target: torch.Tensor,
                        n_ffts: Sequence[int] = FULL_BAND_STFT_FFTS,
                        fmax_hz: Optional[float] = None,
                        sample_rate: int = SAMPLE_RATE,
                        eps: float = 1e-4) -> torch.Tensor:
    """Linear + log magnitude L1 distance averaged over STFT sizes.

    Bins above ``fmax_hz`` are ignored when it is given, so the denoiser
    is not penalised in a band that carries almost no lung sound.
    """
    estimate = estimate.squeeze(1).float()
    target = target.squeeze(1).float()
    total = estimate.new_zeros(())
    # Keep float32: the log of small magnitudes overflows in float16.
    with torch.autocast(device_type=estimate.device.type, enabled=False):
        for n_fft in n_ffts:
            window = torch.hann_window(n_fft, device=estimate.device,
                                       dtype=estimate.dtype)

            def magnitude(waveform):
                return torch.stft(
                    waveform, n_fft=n_fft, hop_length=n_fft // 4,
                    win_length=n_fft, window=window,
                    return_complex=True).abs()

            estimate_mag, target_mag = magnitude(estimate), magnitude(target)
            if fmax_hz is not None:
                n_bins = n_fft // 2 + 1
                keep = math.ceil(float(fmax_hz) / (sample_rate / 2) * n_bins)
                keep = max(1, min(keep, n_bins))
                estimate_mag = estimate_mag[:, :keep]
                target_mag = target_mag[:, :keep]
            total = total + F.l1_loss(estimate_mag, target_mag)
            total = total + F.l1_loss(torch.log(estimate_mag + eps),
                                      torch.log(target_mag + eps))
    return total / len(n_ffts)


class ReconstructionLoss(nn.Module):
    """Waveform L1 + multi-resolution STFT loss."""

    def __init__(self, w_l1: float = 1.0, w_stft: float = 0.7,
                 stft_fmax_hz: Optional[float] = 4000.0,
                 stft_ffts: Optional[Sequence[int]] = None,
                 sample_rate: int = SAMPLE_RATE):
        super().__init__()
        if stft_ffts is None:
            stft_ffts = (FULL_BAND_STFT_FFTS if stft_fmax_hz is None
                         else BAND_LIMITED_STFT_FFTS)
        self.w_l1 = float(w_l1)
        self.w_stft = float(w_stft)
        self.stft_fmax_hz = stft_fmax_hz
        self.stft_ffts = tuple(int(n_fft) for n_fft in stft_ffts)
        self.sample_rate = int(sample_rate)

    def forward(self, estimate: torch.Tensor,
                target: torch.Tensor) -> torch.Tensor:
        loss = estimate.new_zeros(())
        if self.w_l1 > 0:
            loss = loss + self.w_l1 * (estimate - target).abs().mean()
        if self.w_stft > 0:
            loss = loss + self.w_stft * multi_res_stft_loss(
                estimate, target, n_ffts=self.stft_ffts,
                fmax_hz=self.stft_fmax_hz, sample_rate=self.sample_rate)
        return loss


class LumenLoss(nn.Module):
    """``w_cls * cross-entropy + w_rec * reconstruction``.

    ``forward`` returns ``(total, reconstruction, classification)``. The
    reconstruction term is zero when the model has no denoiser.
    """

    def __init__(self, class_weights: Optional[torch.Tensor] = None,
                 use_denoiser: bool = True, w_rec: float = 1.0,
                 w_cls: float = 1.0, w_l1: float = 1.0, w_stft: float = 0.7,
                 stft_fmax_hz: Optional[float] = 4000.0,
                 stft_ffts: Optional[Sequence[int]] = None):
        super().__init__()
        self.use_denoiser = bool(use_denoiser)
        self.w_rec = float(w_rec)
        self.w_cls = float(w_cls)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)
        self.recon_loss = ReconstructionLoss(
            w_l1, w_stft, stft_fmax_hz=stft_fmax_hz, stft_ffts=stft_ffts)

    def forward(self, estimate: Optional[torch.Tensor],
                target_waveform: torch.Tensor, logits: torch.Tensor,
                labels: torch.Tensor):
        cls_loss = self.criterion(logits.float(), labels)
        if not self.use_denoiser:
            return self.w_cls * cls_loss, cls_loss.new_zeros(()), cls_loss
        rec_loss = self.recon_loss(estimate.float(), target_waveform)
        total = self.w_rec * rec_loss + self.w_cls * cls_loss
        return total, rec_loss, cls_loss
