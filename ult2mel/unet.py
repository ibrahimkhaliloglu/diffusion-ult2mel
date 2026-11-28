"""
The generator network: a 1D U-Net over time, with the 80 mel bands as channels (as in Grad-TTS / Matcha-TTS).

    x_t (B, 80, T) ⊕ condition (B, 580, T) → conv → [ResBlock × 2 → ↓2] per level → Res · Attention · Res
                                           → [⊕ skip → ResBlock × 2 → ↑2] per level → conv → velocity (B, 80, T)

Every ResBlock receives the flow time t (sinusoidal embedding → MLP) through FiLM (a scale and a shift per channel).
T must be a multiple of 2^(levels − 1) (`pad_multiple`). The output conv starts at zero, so the untrained network
predicts a zero residual, i.e. "keep the encoder's estimate μ".
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t ∈ [0, 1] (B,) → (B, dim) sinusoidal features of 1000·t."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = 1000.0 * t.float()[:, None] * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


def _groups(c: int) -> int:
    return 8 if c % 8 == 0 else 1


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, emb_dim: int, dropout: float):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(_groups(c_in), c_in), nn.Conv1d(c_in, c_out, 3, padding=1)
        self.film = nn.Linear(emb_dim, 2 * c_out)
        self.norm2, self.conv2 = nn.GroupNorm(_groups(c_out), c_out), nn.Conv1d(c_out, c_out, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(emb)[:, :, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.conv2(self.drop(F.silu(h)))


class Attention(nn.Module):
    """Self-attention over time (no positional encoding: the convolutions give position)."""

    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(c), c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        h = self.norm(x).transpose(1, 2)
        return x + self.attn(h, h, h, need_weights=False)[0].transpose(1, 2)


class UNet1D(nn.Module):
    def __init__(self, in_ch: int = 80, cond_ch: int = 580, out_ch: int = 80, base: int = 128, mults=(1, 2, 2),
                 n_res: int = 2, attn: bool = True, dropout: float = 0.1, time_dim: int = 256):
        super().__init__()
        self.levels = len(mults)
        chs = [base * m for m in mults]
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.time_dim = time_dim
        self.conv_in = nn.Conv1d(in_ch + cond_ch, chs[0], 3, padding=1)

        self.down, self.downsample = nn.ModuleList(), nn.ModuleList()
        c = chs[0]
        for i, ch in enumerate(chs):
            self.down.append(nn.ModuleList(ResBlock(c if j == 0 else ch, ch, time_dim, dropout) for j in range(n_res)))
            c = ch
            self.downsample.append(nn.Conv1d(ch, ch, 3, stride=2, padding=1) if i < self.levels - 1 else nn.Identity())
        self.mid1 = ResBlock(c, c, time_dim, dropout)
        self.mid_attn = Attention(c) if attn else nn.Identity()
        self.mid2 = ResBlock(c, c, time_dim, dropout)

        self.up, self.upsample = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(self.levels)):
            ch = chs[i]
            self.up.append(nn.ModuleList(ResBlock(2 * ch if j == 0 else ch, ch, time_dim, dropout) for j in range(n_res)))
            # after level i (except the top), go up to level i − 1's resolution and width
            self.upsample.append(nn.Conv1d(ch, chs[i - 1], 3, padding=1) if i > 0 else nn.Identity())
        self.norm_out = nn.GroupNorm(_groups(chs[0]), chs[0])
        self.conv_out = nn.Conv1d(chs[0], out_ch, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    @property
    def pad_multiple(self) -> int:
        return 2 ** (self.levels - 1)

    def forward(self, x, t, cond):
        emb = self.time_mlp(timestep_embedding(t, self.time_dim))
        h = self.conv_in(torch.cat([x, cond], dim=1))
        skips = []
        for blocks, down in zip(self.down, self.downsample):
            for b in blocks:
                h = b(h, emb)
            skips.append(h)
            h = down(h)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        for i, (blocks, up) in enumerate(zip(self.up, self.upsample)):
            h = torch.cat([h, skips.pop()], dim=1)
            for b in blocks:
                h = b(h, emb)
            if i < self.levels - 1:
                h = up(F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.conv_out(F.silu(self.norm_out(h)))
