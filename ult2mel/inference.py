"""Whole-utterance prediction and the test-set scores (used by predict.py, evaluate.py and train.py)."""

from __future__ import annotations

import numpy as np
import torch

from ult2mel.data import SpeakerData, ult_frames


@torch.no_grad()
def predict_utterance(model, ult: torch.Tensor, s: int, e: int, seed: int = 0, steps=None, temperature=None,
                      guidance=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Frames [s, e) of the speaker's ultrasound → (generated log-mel, encoder estimate μ as log-mel), each (frames, 80).

    The whole utterance goes through the model in one pass; at its ends the first / last frame is repeated to fill
    the windows. `seed` fixes the noise, so the same seed gives the same sample.
    """
    device = model.mel_mean.device
    x = ult_frames(ult, s, e, s, e, model.half)[None].to(device)
    g = torch.Generator(device=device).manual_seed(seed)
    out, mu = model.generate(x, steps=steps, temperature=temperature, guidance=guidance, generator=g, return_mu=True)
    return (model.to_logmel(out.float())[0].T.cpu().numpy(), model.to_logmel(mu.float())[0].T.cpu().numpy())


def score(model, sp: SpeakerData, utterances, samples: int = 3, **sampling) -> dict:
    """
    Test scores on standardised mel (the training mean and std), over every frame with a full 25-frame window
    (the first and last 12 frames of each utterance are left out, as in slowfast_ult2mel's test MSE):
        mse      MSE of a generated sample (averaged over `samples` samples)
        mu_mse   MSE of the encoder's estimate μ (deterministic)
        gv       global variance: per band and utterance, variance over time of the sample / of the real mel,
                 averaged (1 = as varied as real speech, < 1 = over-smoothed)
    """
    half = model.half
    mean, std = sp.mel_mean.numpy(), sp.mel_std.numpy()
    se, se_mu, gv, frames = 0.0, 0.0, [], 0
    for _, s, e in utterances:
        if e - s < 2 * half + 1:
            continue
        keep = slice(half, e - s - half)
        gt = sp.mel[s:e].numpy()[keep]
        for k in range(samples):
            pred, mu = predict_utterance(model, sp.ult, s, e, seed=1000 * k + s, **sampling)
            p = ((pred - mean) / std)[keep]
            se += ((p - gt) ** 2).mean() * len(gt) / samples
            gv.append((p.var(0) / gt.var(0)).mean())
        se_mu += ((((mu - mean) / std)[keep] - gt) ** 2).mean() * len(gt)
        frames += len(gt)
    return {"mse": se / frames, "mu_mse": se_mu / frames, "gv": float(np.mean(gv)), "frames": frames}
