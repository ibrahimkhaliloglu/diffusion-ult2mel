"""Training helpers: an exponential moving average (EMA) of the weights, and the validation pass."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class EMA:
    """
    Keeps `ema_model`, a running average of the trained model's weights:
        ema = decay * ema + (1 - decay) * weights      after every training step (the first step copies them)
    The average is smoother than the raw weights; it is the model we validate and save.
    """

    def __init__(self, model: nn.Module, decay: float):
        self.decay, self.started = decay, False
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        w = 1.0 - self.decay if self.started else 1.0
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.lerp_(p.detach(), w)
        for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)
        self.started = True


@torch.no_grad()
def validate(model, loader, device: str, sample: bool = True) -> dict:
    """
    Validation losses of `model` over a fixed set of chunks, with fixed noise per batch so that the numbers of
    two validations are comparable:
        flow       flow-matching loss (the model-selection criterion)
        mu_mse     MSE of the encoder's estimate μ
        mse        MSE of one generated sample (sampling settings from the model's config)
        gv         within-chunk variance of the sample / of the real mel (< 1: over-smoothed)
    All on standardised mel.
    """
    model.eval()
    sums, n = {"flow": 0.0, "mu_mse": 0.0, "mse": 0.0, "gv": 0.0}, 0
    use_bf16 = device.startswith("cuda")
    for i, (ult, mel) in enumerate(loader):
        ult, mel = ult.to(device, non_blocking=True), mel.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, mu_mse, flow = model.loss(ult, mel, generator=torch.Generator(device=device).manual_seed(1234 + i))
            if sample:
                out = model.generate(ult, generator=torch.Generator(device=device).manual_seed(99 + i)).float()
        b = mel.shape[0]
        sums["flow"] += flow.item() * b
        sums["mu_mse"] += mu_mse.item() * b
        if sample:
            sums["mse"] += nn.functional.mse_loss(out, mel).item() * b
            sums["gv"] += (out.var(-1).mean() / mel.var(-1).mean()).item() * b
        n += b
    return {k: v / max(n, 1) for k, v in sums.items()}
