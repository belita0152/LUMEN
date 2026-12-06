"""Waveform utilities: noise mixing and denoising quality measures."""
import torch
import torch.nn as nn


def mix_at_snr(clean: torch.Tensor, noise: torch.Tensor,
               snr_db: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Add ``noise`` to ``clean`` (both ``[B, 1, T]``) at ``snr_db`` [B]."""
    clean_power = clean.pow(2).mean(dim=(1, 2), keepdim=True) + eps
    noise_power = noise.pow(2).mean(dim=(1, 2), keepdim=True) + eps
    ratio = torch.pow(10.0, snr_db.view(-1, 1, 1) / 10.0)
    scale = torch.sqrt(clean_power / (noise_power * ratio))
    return clean + scale * noise


def si_sdr(estimate: torch.Tensor, reference: torch.Tensor,
           eps: float = 1e-8) -> torch.Tensor:
    """Scale-invariant signal-to-distortion ratio in dB, shape ``[B]``."""
    estimate = estimate - estimate.mean(dim=(1, 2), keepdim=True)
    reference = reference - reference.mean(dim=(1, 2), keepdim=True)
    alpha = ((estimate * reference).sum(dim=(1, 2), keepdim=True)
             / (reference.pow(2).sum(dim=(1, 2), keepdim=True) + eps))
    target = alpha * reference
    residual = estimate - target
    return 10 * torch.log10((target.pow(2).sum(dim=(1, 2)) + eps)
                            / (residual.pow(2).sum(dim=(1, 2)) + eps))


@torch.no_grad()
def energy_ratio_db(model: nn.Module, x: torch.Tensor,
                    eps: float = 1e-10) -> float:
    """Mean of ``10 log10(E[x^2] / E[model(x)^2])`` over the batch.

    With noise as input a larger value means stronger suppression; with
    a clean signal as input a value near zero means the signal is kept.
    """
    out = model(x)
    power_in = x.pow(2).mean(dim=(1, 2)) + eps
    power_out = out.pow(2).mean(dim=(1, 2)) + eps
    return (10 * torch.log10(power_in / power_out)).mean().item()
