"""Audio Spectrogram Transformer (AST) trunk with one token grid per view.

AST is a DeiT-B/384 distilled vision transformer applied to a 128 x 1024
log-mel spectrogram cut into 16 x 16 patches. LUMEN feeds it three
spectrograms (views) computed with different analysis windows and gives
each view

* its own patch stride, so the tonal view keeps more frequency tokens
  and the transient view keeps more time tokens,
* its own 16 x 16 patch projection, and
* its own position embedding.

The transformer blocks and the class / distillation tokens are shared.
Every view starts from the same AudioSet-pretrained weights: the patch
projection is copied and the 8 x 64 position grid is bilinearly
interpolated to the grid of the view.

Parameter names follow ``timm``'s ``vit_deit_base_distilled_patch16_384``
so the public AST checkpoint (``audioset_16_16_0.4422.pth``) loads
without ``timm``.

Reference: Gong et al., "AST: Audio Spectrogram Transformer"
(https://arxiv.org/abs/2104.01778).
"""
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .fbank import AST_NUM_FRAMES, AST_NUM_MEL_BINS

PATCH_SIZE = 16
EMBED_DIM = 768

Grid = Tuple[int, int]  # (frequency, time)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be a multiple of num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(query, key, value)
        return self.proj(out.transpose(1, 2).reshape(batch, tokens, dim))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """Pre-norm transformer encoder block."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    """Single-channel patch projection: ``[B, 1, F, T]`` -> ``[B, N, D]``."""

    def __init__(self, embed_dim: int = EMBED_DIM, patch: int = PATCH_SIZE,
                 stride: Grid = (PATCH_SIZE, PATCH_SIZE)):
        super().__init__()
        self.proj = nn.Conv2d(1, embed_dim, kernel_size=(patch, patch),
                              stride=tuple(stride))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class ViewPatchEmbed(nn.Module):
    """One independent patch projection per view."""

    def __init__(self, view_strides: Mapping[str, Grid],
                 embed_dim: int = EMBED_DIM, patch: int = PATCH_SIZE):
        super().__init__()
        self.by_view = nn.ModuleDict({
            view: PatchEmbed(embed_dim, patch, stride)
            for view, stride in view_strides.items()})

    def forward(self, x: torch.Tensor, view: str) -> torch.Tensor:
        return self.by_view[view](x)


def interpolate_pos_embed(pos_embed: torch.Tensor, src_grid: Grid,
                          dst_grid: Grid) -> torch.Tensor:
    """Resize a ``[1, 2 + f*t, D]`` position embedding to another grid.

    The two leading (class / distillation) tokens are kept. Following
    the AST code, an axis that grows is bilinearly interpolated and an
    axis that shrinks is centre-cropped; time is handled before
    frequency.
    """
    if tuple(src_grid) == tuple(dst_grid):
        return pos_embed
    dim = pos_embed.shape[-1]
    (src_f, src_t), (dst_f, dst_t) = src_grid, dst_grid
    grid = pos_embed[:, 2:, :].reshape(1, src_f, src_t, dim)
    grid = grid.permute(0, 3, 1, 2)  # [1, D, f, t]
    if dst_t < src_t:
        start = src_t // 2 - dst_t // 2
        grid = grid[:, :, :, start:start + dst_t]
    elif dst_t > src_t:
        grid = F.interpolate(grid, size=(grid.shape[2], dst_t),
                             mode="bilinear", align_corners=False)
    if dst_f < src_f:
        start = src_f // 2 - dst_f // 2
        grid = grid[:, :, start:start + dst_f, :]
    elif dst_f > src_f:
        grid = F.interpolate(grid, size=(dst_f, grid.shape[3]),
                             mode="bilinear", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, dst_f * dst_t, dim)
    return torch.cat([pos_embed[:, :2, :], grid], dim=1)


class DistilledViT(nn.Module):
    """DeiT-B distilled ViT with per-view patch and position embeddings.

    ``pos_embed`` holds the pretrained position embedding of the base
    grid. It is only the source from which the per-view embeddings
    (``view_pos_embed``) are interpolated and is therefore frozen.
    """

    def __init__(self, base_grid: Grid, view_strides: Mapping[str, Grid],
                 view_grids: Mapping[str, Grid], embed_dim: int = EMBED_DIM,
                 depth: int = 12, num_heads: int = 12,
                 mlp_ratio: float = 4.0, patch: int = PATCH_SIZE,
                 grad_checkpoint: bool = False):
        super().__init__()
        self.base_grid = tuple(base_grid)
        self.view_grids = {v: tuple(g) for v, g in view_grids.items()}
        self.embed_dim = embed_dim
        self.grad_checkpoint = grad_checkpoint

        n_base = self.base_grid[0] * self.base_grid[1]
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, n_base + 2, embed_dim), requires_grad=False)
        self.patch_embed = ViewPatchEmbed(view_strides, embed_dim, patch)
        self.blocks = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.view_pos_embed = nn.ParameterDict({
            view: nn.Parameter(torch.zeros(1, f * t + 2, embed_dim))
            for view, (f, t) in self.view_grids.items()})

        for tensor in (self.cls_token, self.dist_token, self.pos_embed):
            nn.init.trunc_normal_(tensor, std=0.02, a=-0.04, b=0.04)
        self.apply(self._init_weights)
        self._share_initial_view_parameters()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02, a=-0.04, b=0.04)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @torch.no_grad()
    def _share_initial_view_parameters(self) -> None:
        """Start every view from the same projection and position grid."""
        embeds = list(self.patch_embed.by_view.values())
        for embed in embeds[1:]:
            embed.load_state_dict(embeds[0].state_dict())
        for view, grid in self.view_grids.items():
            self.view_pos_embed[view].copy_(
                interpolate_pos_embed(self.pos_embed, self.base_grid, grid))

    def load_pretrained(self, state: Mapping[str, torch.Tensor]) -> None:
        """Load single-view AST weights and expand them to every view."""
        expanded: Dict[str, torch.Tensor] = {}
        for name, value in state.items():
            if name.startswith("patch_embed."):
                suffix = name[len("patch_embed."):]
                for view in self.view_grids:
                    expanded[f"patch_embed.by_view.{view}.{suffix}"] = value
            else:
                expanded[name] = value
        pos_embed = expanded.get("pos_embed")
        if pos_embed is None or pos_embed.shape != self.pos_embed.shape:
            found = None if pos_embed is None else tuple(pos_embed.shape)
            raise RuntimeError(
                f"pretrained pos_embed {found} does not match the "
                f"{self.base_grid[0]}x{self.base_grid[1]} base grid; use "
                "the stride-16 AST checkpoint audioset_16_16_0.4422.pth")
        for view, grid in self.view_grids.items():
            expanded[f"view_pos_embed.{view}"] = interpolate_pos_embed(
                pos_embed, self.base_grid, grid)
        self.load_state_dict(expanded, strict=True)

    def forward(self, x: torch.Tensor, view: str) -> torch.Tensor:
        """``[B, 1, F, T]`` -> tokens ``[B, 2 + N, D]`` for one view."""
        x = self.patch_embed(x, view)
        pos_embed = self.view_pos_embed[view]
        if x.shape[1] != pos_embed.shape[1] - 2:
            raise ValueError(
                f"patch count {x.shape[1]} != position count "
                f"{pos_embed.shape[1] - 2} for view '{view}'")
        batch = x.shape[0]
        x = torch.cat([self.cls_token.expand(batch, -1, -1),
                       self.dist_token.expand(batch, -1, -1), x], dim=1)
        x = x + pos_embed
        use_checkpoint = (self.grad_checkpoint and self.training
                          and torch.is_grad_enabled())
        for block in self.blocks:
            if use_checkpoint:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.norm(x)


def read_ast_checkpoint(path) -> Dict[str, torch.Tensor]:
    """Read the ViT weights (``module.v.*``) of a public AST checkpoint."""
    raw = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict):
        raw = raw["state_dict"]
    state = {}
    for key, value in raw.items():
        name = key[len("module."):] if key.startswith("module.") else key
        # Skip the AudioSet classification head (mlp_head.*, v.head*).
        if name.startswith("v.") and not name.startswith("v.head"):
            state[name[2:]] = value
    if not state:
        raise RuntimeError(f"no AST weights (v.*) found in {path}")
    return state


class ASTTrunk(nn.Module):
    """Shared AST encoder that turns each view into a token grid.

    Args:
        view_strides: ``{view: (frequency stride, time stride)}`` of the
            16 x 16 patches. The dictionary order defines the views.
        pretrained: Path of ``audioset_16_16_0.4422.pth``, or ``None``
            for random initialisation.
        grad_checkpoint: Recompute block activations during the backward
            pass to save memory (slower, numerically the same).
    """

    def __init__(self, view_strides: Mapping[str, Grid],
                 pretrained=None, grad_checkpoint: bool = False,
                 n_mels: int = AST_NUM_MEL_BINS,
                 n_frames: int = AST_NUM_FRAMES):
        super().__init__()
        self.fdim, self.tdim = int(n_mels), int(n_frames)
        self.views: Sequence[str] = tuple(view_strides)
        if not self.views:
            raise ValueError("at least one view is required")
        self.view_strides: Dict[str, Grid] = {}
        self.view_grid_hw: Dict[str, Grid] = {}
        for view, (f_stride, t_stride) in view_strides.items():
            if not (1 <= f_stride <= PATCH_SIZE
                    and 1 <= t_stride <= PATCH_SIZE):
                raise ValueError(
                    f"{view}: strides must be in 1..{PATCH_SIZE}, got "
                    f"{f_stride}x{t_stride}")
            self.view_strides[view] = (int(f_stride), int(t_stride))
            self.view_grid_hw[view] = self._grid(f_stride, t_stride)
        self.grid_hw = self._grid(PATCH_SIZE, PATCH_SIZE)
        self.vit = DistilledViT(self.grid_hw, self.view_strides,
                                self.view_grid_hw,
                                grad_checkpoint=grad_checkpoint)
        self.embed_dim = self.vit.embed_dim
        self.pretrained = None if pretrained is None else str(pretrained)
        if pretrained is not None:
            path = Path(pretrained)
            if not path.is_file():
                raise FileNotFoundError(
                    f"AST checkpoint not found: {path}")
            self.vit.load_pretrained(read_ast_checkpoint(path))

    def _grid(self, f_stride: int, t_stride: int) -> Grid:
        return ((self.fdim - PATCH_SIZE) // f_stride + 1,
                (self.tdim - PATCH_SIZE) // t_stride + 1)

    def describe(self) -> str:
        parts = []
        for view in self.views:
            f_stride, t_stride = self.view_strides[view]
            f, t = self.view_grid_hw[view]
            parts.append(f"{view} stride {f_stride}x{t_stride} -> "
                         f"grid {f}x{t} ({2 + f * t} tokens)")
        n_params = sum(p.numel() for p in self.vit.parameters())
        return (f"AST(DeiT-B) input {self.fdim}x{self.tdim} | "
                f"pretrained={self.pretrained} | {n_params:,} params | "
                + ", ".join(parts))

    def forward(self, fbank: torch.Tensor, view: str) -> torch.Tensor:
        """``[B, 1, F, T]`` log-mel -> feature grid ``[B, D, f, t]``."""
        if fbank.shape[-2:] != (self.fdim, self.tdim):
            raise ValueError(
                f"AST input must be [B, 1, {self.fdim}, {self.tdim}], got "
                f"{tuple(fbank.shape)}")
        tokens = self.vit(fbank, view)
        f, t = self.view_grid_hw[view]
        grid = tokens[:, 2:, :].transpose(1, 2)
        return grid.reshape(tokens.shape[0], self.embed_dim, f, t)
