"""Batched, differentiable Kaldi-compatible log-mel filterbank.

The Audio Spectrogram Transformer (AST) was pretrained on features from
``torchaudio.compliance.kaldi.fbank``. That function works on a single
waveform and is not meant to sit inside a model, so this module
reimplements it with plain torch operations. Gradients can then flow
from the classifier back into the denoiser, and a whole batch is
processed at once. The output matches the torchaudio values.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000

# Input normalisation used when AST was pretrained on AudioSet.
AST_NORM_MEAN = -4.2677393
AST_NORM_STD = 4.5689974
AST_NORM_STD_SCALE = 2.0

AST_NUM_MEL_BINS = 128
AST_NUM_FRAMES = 1024  # 10 ms hop -> 10.24 s

_KALDI_EPS = float(torch.finfo(torch.float32).eps)


def _mel_scale(freq: torch.Tensor) -> torch.Tensor:
    return 1127.0 * (1.0 + freq / 700.0).log()


def kaldi_mel_banks(num_bins: int, padded_window_size: int,
                    sample_rate: float, low_freq: float = 20.0,
                    high_freq: float = 0.0) -> torch.Tensor:
    """Triangular mel filters, shape ``[num_bins, padded_window_size//2+1]``.

    Same values as ``torchaudio.compliance.kaldi.get_mel_banks``. Kaldi
    builds ``padded_window_size // 2`` columns and appends one zero
    column inside ``fbank``; the zero column is appended here instead.
    """
    if padded_window_size % 2 != 0:
        raise ValueError("padded_window_size must be even")
    num_fft_bins = padded_window_size // 2
    nyquist = 0.5 * sample_rate
    if high_freq <= 0.0:
        high_freq = high_freq + nyquist
    if not 0.0 <= low_freq < high_freq <= nyquist:
        raise ValueError(
            f"invalid frequency range: low {low_freq}, high {high_freq}, "
            f"nyquist {nyquist}")
    fft_bin_width = sample_rate / padded_window_size
    mel_low = _mel_scale(torch.tensor(low_freq, dtype=torch.float64))
    mel_high = _mel_scale(torch.tensor(high_freq, dtype=torch.float64))
    mel_delta = (mel_high - mel_low) / (num_bins + 1)
    bins = torch.arange(num_bins, dtype=torch.float64).unsqueeze(1)
    left = mel_low + bins * mel_delta
    center = mel_low + (bins + 1.0) * mel_delta
    right = mel_low + (bins + 2.0) * mel_delta
    mel = _mel_scale(
        fft_bin_width * torch.arange(num_fft_bins, dtype=torch.float64)
    ).unsqueeze(0)
    up_slope = (mel - left) / (center - left)
    down_slope = (right - mel) / (right - center)
    banks = torch.clamp_min(torch.minimum(up_slope, down_slope), 0.0)
    return F.pad(banks, (0, 1)).to(torch.float32)


class KaldiFbank(nn.Module):
    """Waveform ``[B, 1, N]`` -> normalised log-mel ``[B, 1, n_mels, T]``.

    Settings follow the AST recipe: Hann window, 10 ms frame shift,
    128 mel bins, pre-emphasis 0.97, DC-offset removal, 20 Hz low
    cut-off and no dither. Only the analysis window length changes
    between LUMEN views.

    Args:
        frame_length_ms: Analysis window length in milliseconds.
        frame_shift_ms: Hop between frames in milliseconds.
        n_mels: Number of mel bins.
        target_frames: The log-mel is zero-padded (or cut) to this many
            frames before normalisation, as in the AST data loader.
            ``None`` keeps the natural length.
        sample_rate: Input sampling rate in Hz.
    """

    def __init__(self, frame_length_ms: float = 25.0,
                 frame_shift_ms: float = 10.0,
                 n_mels: int = AST_NUM_MEL_BINS,
                 target_frames: Optional[int] = AST_NUM_FRAMES,
                 sample_rate: int = SAMPLE_RATE,
                 low_freq: float = 20.0, preemphasis: float = 0.97,
                 norm_mean: float = AST_NORM_MEAN,
                 norm_std: float = AST_NORM_STD,
                 norm_std_scale: float = AST_NORM_STD_SCALE):
        super().__init__()
        self.frame_length_ms = float(frame_length_ms)
        self.frame_shift_ms = float(frame_shift_ms)
        self.n_mels = int(n_mels)
        self.window_size = int(sample_rate * frame_length_ms * 0.001)
        self.window_shift = int(sample_rate * frame_shift_ms * 0.001)
        if self.window_size < 2 or self.window_shift < 1:
            raise ValueError("frame length / frame shift is too short")
        # Kaldi rounds the FFT size up to the next power of two.
        self.padded_window_size = 1 << (self.window_size - 1).bit_length()
        if self.n_mels > self.padded_window_size // 2:
            raise ValueError(
                f"n_mels {self.n_mels} exceeds the number of FFT bins "
                f"{self.padded_window_size // 2}; use a longer window "
                f"than {frame_length_ms} ms")
        self.preemphasis = float(preemphasis)
        self.norm_mean = float(norm_mean)
        self.norm_std = float(norm_std)
        self.norm_std_scale = float(norm_std_scale)
        self.target_frames = (
            None if target_frames is None else int(target_frames))
        self.register_buffer(
            "window", torch.hann_window(self.window_size, periodic=False))
        self.register_buffer("fb", kaldi_mel_banks(
            self.n_mels, self.padded_window_size, float(sample_rate),
            low_freq=low_freq))

    def extra_repr(self) -> str:
        return (f"n_mels={self.n_mels}, window={self.frame_length_ms:g}ms "
                f"({self.window_size}->{self.padded_window_size}), "
                f"shift={self.frame_shift_ms:g}ms, "
                f"target_frames={self.target_frames}")

    def log_fbank(self, x: torch.Tensor) -> torch.Tensor:
        """Unnormalised, unpadded log-mel ``[B, T, n_mels]``."""
        if x.ndim == 3:
            if x.shape[1] != 1:
                raise ValueError(
                    f"only mono waveforms are supported: {tuple(x.shape)}")
            x = x.squeeze(1)
        elif x.ndim != 2:
            raise ValueError(
                f"input must be [B, 1, N] or [B, N]: {tuple(x.shape)}")
        if x.shape[-1] < self.window_size:
            raise ValueError(
                f"waveform length {x.shape[-1]} is shorter than the "
                f"analysis window {self.window_size}")
        frames = x.unfold(-1, self.window_size, self.window_shift)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        if self.preemphasis != 0.0:
            # Kaldi replicates the first sample as its own predecessor.
            previous = torch.cat([frames[..., :1], frames[..., :-1]], dim=-1)
            frames = frames - self.preemphasis * previous
        frames = frames * self.window
        if self.padded_window_size > self.window_size:
            frames = F.pad(
                frames, (0, self.padded_window_size - self.window_size))
        power = torch.fft.rfft(frames, dim=-1).abs().pow(2)
        mel = torch.matmul(power, self.fb.t())
        return torch.clamp_min(mel, _KALDI_EPS).log()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Always compute the features in float32: half precision is not
        # accurate enough for the FFT and the logarithm.
        with torch.autocast(device_type=x.device.type, enabled=False):
            mel = self.log_fbank(x.float())
            if self.target_frames is not None:
                n_frames = mel.shape[1]
                if n_frames < self.target_frames:
                    mel = F.pad(
                        mel, (0, 0, 0, self.target_frames - n_frames))
                elif n_frames > self.target_frames:
                    mel = mel[:, :self.target_frames]
            mel = (mel - self.norm_mean) / (
                self.norm_std * self.norm_std_scale)
            return mel.transpose(1, 2).unsqueeze(1)
