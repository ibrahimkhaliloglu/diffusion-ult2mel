"""
Score a model on a speaker's test set (the numbers reported in README.md).

    python evaluate.py --speaker 01fi                                      # our pretrained model
    python evaluate.py --speaker 01fi --checkpoint runs/cnn3d_unet_01fi_.../best.pt
    python evaluate.py --speaker 01fi --temperature 0                      # other sampling settings

Scores are on standardised mel (training mean and std), over every test frame with a full 25-frame window:
    MSE (generated)   mean squared error of generated samples (lower is better; sampling adds detail that is
                      plausible but not exactly the recording's, so it is higher than the encoder's)
    MSE (encoder μ)   the encoder's deterministic estimate alone
    GV                variance over time of the generated mel / of the real mel (1 = as varied as real speech;
                      regression models are over-smoothed, about 0.7)
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import torch

from ult2mel import load_config
from ult2mel.data import load_speaker
from ult2mel.inference import score
from ult2mel.model import CNN3DUNet

if __name__ == "__main__":
    p = ArgumentParser(description="Test-set scores of a 3D CNN + U-Net model.")
    p.add_argument("--speaker", required=True, help="01fi, 02fe, 03mn or 04me")
    p.add_argument("--checkpoint", type=Path, default=None, help="Model file; default pretrained/{speaker}.pt")
    p.add_argument("--samples", type=int, default=3, help="Generated samples per utterance")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--guidance", type=float, default=None)
    p.add_argument("--config", default="config.yml")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    cfg = load_config(args.config)
    checkpoint = args.checkpoint or Path("pretrained") / f"{args.speaker}.pt"
    model = CNN3DUNet.load(checkpoint, device=args.device)
    sp = load_speaker(cfg, args.speaker)
    sampling = dict(steps=args.steps, temperature=args.temperature, guidance=args.guidance)
    shown = {k: v if v is not None else model.config[k] for k, v in sampling.items()}
    print(f"model: {checkpoint} | sampling: {shown['steps']} steps, temperature {shown['temperature']}, "
          f"guidance {shown['guidance']} | {args.samples} samples per utterance")
    s = score(model, sp, sp.test, samples=args.samples, **sampling)
    print(f"test MSE (generated): {s['mse']:.4f}   (standardised mel, {s['frames']} frames)")
    print(f"test MSE (encoder μ): {s['mu_mse']:.4f}")
    print(f"test GV:              {s['gv']:.3f}")
