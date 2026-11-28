"""
The full model: a 3D CNN encoder and a flow-matching U-Net generator, trained together, one model per speaker.

Input : a chunk of raw ultrasound frames, uint8, shape (batch, T + 24, 64, 128)
        (T target frames plus 12 frames of context on each side, for the 25-frame windows)
Output: T mel frames, shape (batch, 80, T)

    encoder    every frame's 25-frame window → features h (500) and a mel estimate μ (80)     (ult2mel/encoder.py)
    generator  a 1D U-Net that turns Gaussian noise into the residual y = mel − μ, conditioned on [μ, h]
               (ult2mel/unet.py), trained with optimal-transport conditional flow matching
    output     mel = μ + generated residual

Training loss = MSE(μ, mel) + flow-matching loss on y. μ is not detached: the generator's gradient also reaches
the encoder (joint training, as in Grad-TTS). All mels are standardised per band with the training mean and std,
which the model stores, so a saved model file is all you need to predict. See README.md for diagrams.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ult2mel.encoder import CNN3DEncoder
from ult2mel.unet import UNet1D


class CNN3DUNet(nn.Module):
    def __init__(self, n_lines: int = 64, n_pixels: int = 128, n_melband: int = 80,
                 n_frames: int = 25, conv_filters=(30, 60, 90, 85), kernel_size: int = 13, time_kernel: int = 5,
                 time_stride: int = 5, dense_units: int = 500, dropout_rate: float = 0.3,
                 unet_base: int = 128, unet_mults=(1, 2, 2), unet_n_res: int = 2, unet_attn: bool = True,
                 unet_dropout: float = 0.1, time_dim: int = 256, cond_dropout: float = 0.1, sigma_min: float = 1e-4,
                 steps: int = 10, temperature: float = 0.5, guidance: float = 2.0):
        super().__init__()
        self.config = dict(n_lines=n_lines, n_pixels=n_pixels, n_melband=n_melband, n_frames=n_frames,
                           conv_filters=list(conv_filters), kernel_size=kernel_size, time_kernel=time_kernel,
                           time_stride=time_stride, dense_units=dense_units, dropout_rate=dropout_rate,
                           unet_base=unet_base, unet_mults=list(unet_mults), unet_n_res=unet_n_res,
                           unet_attn=unet_attn, unet_dropout=unet_dropout, time_dim=time_dim,
                           cond_dropout=cond_dropout, sigma_min=sigma_min, steps=steps, temperature=temperature,
                           guidance=guidance)
        self.encoder = CNN3DEncoder(n_frames, n_lines, n_pixels, n_melband, conv_filters, kernel_size, time_kernel,
                                    time_stride, dense_units, dropout_rate)
        self.unet = UNet1D(n_melband, n_melband + dense_units, n_melband, unet_base, unet_mults, unet_n_res,
                           unet_attn, unet_dropout, time_dim)
        self.half = n_frames // 2          # context frames needed on each side of a chunk
        self.cond_dropout, self.sigma_min = cond_dropout, sigma_min
        # Training-set mel statistics: the network works on standardised mels, these turn them back into log-mels
        self.register_buffer("mel_mean", torch.zeros(n_melband))
        self.register_buffer("mel_std", torch.ones(n_melband))

    # ------------------------------------------------------------------ pieces

    def encode(self, ult: torch.Tensor):
        """ult (B, T + 24, H, W) → μ (B, 80, T) and the U-Net condition [μ, h] (B, 580, T), both float32."""
        h, mu = self.encoder(ult)
        mu = mu.float()
        return mu, torch.cat([mu, h.float()], dim=1)

    # ------------------------------------------------------------------ training

    def loss(self, ult: torch.Tensor, mel: torch.Tensor, generator: torch.Generator | None = None):
        """
        ult (B, T + 24, H, W) uint8, mel (B, 80, T) standardised → (total loss, MSE of μ, flow-matching loss).

        Flow matching (Lipman et al. 2023): x_t = (1 − (1 − σ)t)·x0 + t·y with noise x0 ~ N(0, I) and data y;
        the U-Net learns the velocity y − (1 − σ)·x0 that carries x_t towards y.
        """
        mu, cond = self.encode(ult)
        mel = mel.float()
        prior_mse = F.mse_loss(mu, mel)
        y = mel - mu                                       # the residual the generator models
        if self.training and self.cond_dropout > 0:        # classifier-free guidance: sometimes no condition
            keep = (torch.rand(cond.shape[0], device=cond.device) >= self.cond_dropout).float()
            cond = cond * keep[:, None, None]
        t = torch.rand(y.shape[0], device=y.device, generator=generator)
        x0 = torch.randn(y.shape, device=y.device, generator=generator)
        tt = t[:, None, None]
        xt = (1 - (1 - self.sigma_min) * tt) * x0 + tt * y
        flow = F.mse_loss(self.unet(xt, t, cond).float(), y - (1 - self.sigma_min) * x0)
        return prior_mse + flow, prior_mse, flow

    # ------------------------------------------------------------------ generation

    @torch.no_grad()
    def generate(self, ult: torch.Tensor, steps: int | None = None, temperature: float | None = None,
                 guidance: float | None = None, generator: torch.Generator | None = None, return_mu: bool = False):
        """
        ult (B, T + 24, H, W) uint8 → standardised mel (B, 80, T) (and μ with return_mu).

        Sampling: start from noise × temperature at t = 0 and take `steps` Euler steps along the predicted velocity
        to t = 1. With guidance g ≠ 1 the velocity is v_uncond + g · (v_cond − v_uncond).
        """
        steps = self.config["steps"] if steps is None else steps
        temperature = self.config["temperature"] if temperature is None else temperature
        guidance = self.config["guidance"] if guidance is None else guidance
        T = ult.shape[1] - 2 * self.half
        pad = (-T) % self.unet.pad_multiple  # the U-Net needs T divisible by 4: repeat the last frame
        if pad:
            ult = torch.cat([ult, ult[:, -1:].expand(-1, pad, -1, -1)], dim=1)
        mu, cond = self.encode(ult)
        if guidance != 1.0:
            cond = torch.cat([cond, torch.zeros_like(cond)])

        def velocity(x, t):
            if guidance == 1.0:
                return self.unet(x, t, cond).float()
            v_cond, v_uncond = self.unet(torch.cat([x, x]), torch.cat([t, t]), cond).float().chunk(2)
            return v_uncond + guidance * (v_cond - v_uncond)

        x = torch.randn(mu.shape, device=mu.device, generator=generator) * temperature
        for i in range(steps):
            t = torch.full((mu.shape[0],), i / steps, device=mu.device)
            x = x + velocity(x, t) / steps
        out = (mu + x)[..., :T]
        return (out, mu[..., :T]) if return_mu else out

    def to_logmel(self, mel: torch.Tensor) -> torch.Tensor:
        """Standardised (B, 80, T) → log-mel (B, 80, T) on HiFi-GAN's scale."""
        return mel * self.mel_std[:, None] + self.mel_mean[:, None]

    # ------------------------------------------------------------------ saving and loading

    def save(self, path: str | Path, **extra) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "CNN3DUNet":
        ckpt = torch.load(path, map_location=device, weights_only=True)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        return model.to(device).eval()
