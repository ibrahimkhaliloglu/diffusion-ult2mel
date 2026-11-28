"""
The encoder: the 3D CNN of Tóth & Shandiz (2021) slid over a chunk of ultrasound, one 25-frame window per frame.

    window of 25 frames (25, 64, 128), pixels scaled to [-1, 1]
      → Conv3d 30, kernel 5×13×13, stride (5, 2, 2)    the 25 frames become 5 groups of 5
      → Conv3d 60, 1×13×13, stride (1, 2, 2) → max-pool (1, 2, 2)
      → Conv3d 90, 1×13×13, stride (1, 2, 1)
      → Conv3d 85, 1×13×13, stride (1, 2, 2) → max-pool (1, 2, 2)      every conv: Swish, Dropout3d
      → flatten → Dense 500 + Swish + Dropout = features h        (conditions the U-Net)
      → Dense 80                              = mel estimate μ     (standardised mel)

Only the first conv looks across time, and its time kernel equals its time stride (5), so a window is 5 independent
groups of 5 frames. Neighbouring windows share most groups, so every group start is computed once (time stride 1)
and each window gathers its 5 groups: identical to running the CNN window by window, about 25 times cheaper.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(c_in: int, c_out: int, kernel, stride, dropout: float) -> list[nn.Module]:
    """Conv3d ('same' padding in space, none in time) → Swish → Dropout3d (drops whole feature maps)."""
    return [nn.Conv3d(c_in, c_out, kernel, stride=stride, padding=(0, kernel[1] // 2, kernel[2] // 2)),
            nn.SiLU(inplace=True), nn.Dropout3d(dropout)]


class CNN3DEncoder(nn.Module):
    def __init__(self, n_frames: int = 25, n_lines: int = 64, n_pixels: int = 128, n_melband: int = 80,
                 conv_filters=(30, 60, 90, 85), kernel_size: int = 13, time_kernel: int = 5, time_stride: int = 5,
                 dense_units: int = 500, dropout_rate: float = 0.3):
        super().__init__()
        if time_kernel != time_stride or n_frames % time_stride or n_frames % 2 == 0:
            raise ValueError("need time_kernel == time_stride, n_frames a multiple of it, and n_frames odd")
        f, ks = list(conv_filters), kernel_size
        self.n_frames, self.half = n_frames, n_frames // 2
        self.stem = nn.Conv3d(1, f[0], (time_kernel, ks, ks), stride=(time_stride, 2, 2), padding=(0, ks // 2, ks // 2))
        self.body = nn.Sequential(
            nn.SiLU(inplace=True), nn.Dropout3d(dropout_rate),
            *conv_block(f[0], f[1], (1, ks, ks), (1, 2, 2), dropout_rate),
            nn.MaxPool3d((1, 2, 2)),
            *conv_block(f[1], f[2], (1, ks, ks), (1, 2, 1), dropout_rate),
            *conv_block(f[2], f[3], (1, ks, ks), (1, 2, 2), dropout_rate),
            nn.MaxPool3d((1, 2, 2)),
        )
        with torch.no_grad():
            flat = self.body(self.stem(torch.zeros(1, 1, n_frames, n_lines, n_pixels))).numel()
        self.fc = nn.Sequential(nn.Linear(flat, dense_units), nn.SiLU(inplace=True), nn.Dropout(dropout_rate))
        self.mel_out = nn.Linear(dense_units, n_melband)
        self.dim = dense_units

        for m in self.modules():  # Keras defaults: he_uniform kernels, zero biases, glorot on the output layer
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.mel_out.weight)

    def forward(self, ult: torch.Tensor):
        """
        ult uint8 (B, T + n_frames − 1, H, W): T target frames plus half a window of context on each side
        → features h (B, dense_units, T), μ (B, n_melband, T).
        """
        b, t = ult.shape[0], ult.shape[1] - 2 * self.half
        x = ult.float().div(255.0).mul(2.0).sub(1.0).unsqueeze(1)              # (B, 1, T + 24, H, W)
        st = self.stem
        g = F.conv3d(x, st.weight, st.bias, stride=(1, *st.stride[1:]), padding=st.padding)  # every group start
        g = self.body(g)                                                         # (B, C, T + 20, h, w)
        ts = st.stride[0]
        starts = torch.arange(t, device=x.device)[:, None] + ts * torch.arange(self.n_frames // ts, device=x.device)
        w = g[:, :, starts]                                                      # (B, C, T, groups, h, w)
        w = w.permute(0, 2, 1, 3, 4, 5).reshape(b * t, -1)                       # one window per row
        h = self.fc(w)
        mu = self.mel_out(h)
        return h.view(b, t, -1).transpose(1, 2), mu.view(b, t, -1).transpose(1, 2)
