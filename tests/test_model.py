"""CPU tests; no dataset or pretrained weights are needed.

    pytest tests
"""
import pytest
import torch

from lumen import LUMEN, LumenConfig
from lumen.models.ast import interpolate_pos_embed
from lumen.models.fbank import KaldiFbank

N_PARAMETERS = 91_241_430  # 5-class model with the denoiser


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return LUMEN(LumenConfig()).eval()


def test_parameter_count(model):
    assert sum(p.numel() for p in model.parameters()) == N_PARAMETERS


def test_view_grids(model):
    assert model.trunk.view_grid_hw == {
        "tonal": (15, 64), "transient": (8, 127), "square": (8, 64)}


def test_forward_shapes(model):
    waveform = 0.05 * torch.randn(2, 1, 160000)
    with torch.no_grad():
        denoised, logits = model(waveform)
    assert denoised.shape == waveform.shape
    assert logits.shape == (2, 5)
    assert torch.isfinite(logits).all()


def test_views_start_from_the_same_weights(model):
    embeds = list(model.trunk.vit.patch_embed.by_view.values())
    for embed in embeds[1:]:
        assert torch.equal(embed.proj.weight, embeds[0].proj.weight)
        assert embed.proj.weight is not embeds[0].proj.weight
    vit = model.trunk.vit
    assert torch.equal(vit.view_pos_embed["square"], vit.pos_embed)
    assert not vit.pos_embed.requires_grad


def test_checkpoint_key_layout(model):
    """Names that released checkpoints rely on must not change."""
    keys = set(model.state_dict())
    for name in (
            "dunet.down_blocks.0.conv.block.0.weight",
            "dunet.final_conv.bias",
            "trunk.vit.cls_token",
            "trunk.vit.pos_embed",
            "trunk.vit.patch_embed.by_view.tonal.proj.weight",
            "trunk.vit.blocks.11.mlp.fc2.bias",
            "trunk.vit.view_pos_embed.transient",
            "view_frontends.0.window",
            "view_frontends.2.fb",
            "classifier.branches.0.proj.0.weight",
            "classifier.branches.1.frequency_reduce.0.weight",
            "classifier.branches.2.pool.temporal.6.running_var",
            "classifier.branches.2.pool.attention.2.bias",
            "classifier.branches.0.pool.projection.1.weight",
            "classifier.fc.4.weight"):
        assert name in keys, name
    assert len(keys) == 387


def test_model_without_denoiser():
    config = LumenConfig(num_classes=4, views=("square",),
                         use_denoiser=False)
    model = LUMEN(config).eval()
    with torch.no_grad():
        denoised, logits = model(0.05 * torch.randn(1, 1, 160000))
    assert denoised is None
    assert logits.shape == (1, 4)


def test_fbank_matches_torchaudio():
    kaldi = pytest.importorskip("torchaudio.compliance.kaldi")
    waveform = 0.1 * torch.randn(1, 16000)
    for window_ms in (25.0, 32.0, 128.0):
        expected = kaldi.fbank(
            waveform, htk_compat=True, sample_frequency=16000,
            use_energy=False, window_type="hanning", num_mel_bins=128,
            dither=0.0, frame_shift=10, frame_length=window_ms)
        frontend = KaldiFbank(frame_length_ms=window_ms, target_frames=None)
        actual = frontend.log_fbank(waveform)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_interpolate_pos_embed_keeps_tokens_and_shape():
    pos_embed = torch.randn(1, 2 + 8 * 64, 16)
    resized = interpolate_pos_embed(pos_embed, (8, 64), (15, 127))
    assert resized.shape == (1, 2 + 15 * 127, 16)
    assert torch.equal(resized[:, :2], pos_embed[:, :2])
    same = interpolate_pos_embed(pos_embed, (8, 64), (8, 64))
    assert same is pos_embed
