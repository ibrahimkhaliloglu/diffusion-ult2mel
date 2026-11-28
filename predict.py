"""
Step 3: predict mel spectrograms from ultrasound with a trained model.

    python predict.py --speaker 01fi --list                            # show the test utterances
    python predict.py --speaker 01fi --utterance 004_xaud --plot       # our pretrained model
    python predict.py --speaker 01fi --all                             # every test utterance
    python predict.py --speaker 01fi --utterance 004_xaud --samples 3 --temperature 1.0
    python predict.py --speaker 01fi --checkpoint runs/cnn3d_unet_01fi_.../best.pt --utterance 004_xaud

Without --checkpoint the pretrained model pretrained/{speaker}.pt is used. The model is generative: every sample is
a different, equally plausible mel spectrogram. --seed fixes the noise, so the same seed gives the same result.

Saved to predictions/ (change with --out-dir):
    {speaker}_{utterance}_pred.npy   generated log-mel, shape (frames, 80)   (_pred_s1.npy, ... with --samples > 1)
    {speaker}_{utterance}_mu.npy     the encoder's estimate μ (the regression part alone), same shape
    {speaker}_{utterance}_gt.npy     log-mel of the real audio, same shape
    {speaker}_{utterance}.png        real, μ and generated spectrograms (with --plot)
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from ult2mel import load_config
from ult2mel.data import load_speaker
from ult2mel.inference import predict_utterance
from ult2mel.model import CNN3DUNet


def save_plot(gt: np.ndarray, mu: np.ndarray, pred: np.ndarray, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    vmin, vmax = gt.min(), gt.max()
    for ax, mel, name in zip(axes, (gt, mu, pred), ("Original (from audio)", "Encoder estimate μ (regression only)",
                                                    "Generated (3D CNN + U-Net, from ultrasound)")):
        ax.imshow(mel.T, aspect="auto", origin="lower", vmin=vmin, vmax=vmax, cmap="magma")
        ax.set_title(name)
        ax.set_ylabel("mel band")
    axes[-1].set_xlabel("frame (12.3 ms each)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(args) -> None:
    cfg = load_config(args.config)
    sp = load_speaker(cfg, args.speaker)

    if args.list or not (args.utterance or args.all):
        print(f"Test utterances of {args.speaker}:")
        for name, start, end in sp.test:
            print(f"  {name:<12s} {end - start:5d} frames")
        print("\nPick one with --utterance NAME, or use --all.")
        return

    utts = sp.test if args.all else [u for u in sp.test if u[0] == args.utterance]
    if not utts:
        raise SystemExit(f"'{args.utterance}' is not a test utterance of {args.speaker}. Use --list to see them.")

    checkpoint = args.checkpoint or Path("pretrained") / f"{args.speaker}.pt"
    model = CNN3DUNet.load(checkpoint, device=args.device)
    c = model.config
    steps = args.steps if args.steps is not None else c["steps"]
    temperature = args.temperature if args.temperature is not None else c["temperature"]
    guidance = args.guidance if args.guidance is not None else c["guidance"]
    print(f"model: {checkpoint} | sampling: {steps} steps, temperature {temperature}, guidance {guidance}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mean, std = sp.mel_mean.numpy(), sp.mel_std.numpy()
    for name, s, e in utts:
        gt = sp.mel[s:e].numpy() * std + mean
        stem = args.out_dir / f"{args.speaker}_{name}"
        np.save(f"{stem}_gt.npy", gt)
        for k in range(args.samples):
            pred, mu = predict_utterance(model, sp.ult, s, e, seed=args.seed + k, steps=steps,
                                         temperature=temperature, guidance=guidance)
            out = f"{stem}_pred.npy" if k == 0 else f"{stem}_pred_s{k}.npy"
            np.save(out, pred)
            print(f"  {name:<12s} {len(gt):5d} frames   MSE {np.mean((pred - gt) ** 2):.3f} (log-mel)   -> {out}")
            if k == 0:
                np.save(f"{stem}_mu.npy", mu)
                if args.plot:
                    save_plot(gt, mu, pred, Path(f"{stem}.png"), f"{args.speaker} {name}")
                    print(f"  {'':<12s} plot -> {stem}.png")


if __name__ == "__main__":
    p = ArgumentParser(description="Predict mel spectrograms from TaL80 ultrasound.")
    p.add_argument("--speaker", required=True, help="01fi, 02fe, 03mn or 04me")
    p.add_argument("--checkpoint", type=Path, default=None, help="Model file; default pretrained/{speaker}.pt")
    p.add_argument("--utterance", default=None, help="A test utterance, e.g. 004_xaud")
    p.add_argument("--all", action="store_true", help="Predict every test utterance")
    p.add_argument("--list", action="store_true", help="List the test utterances and exit")
    p.add_argument("--plot", action="store_true", help="Also save a PNG of original, μ and generated mel")
    p.add_argument("--samples", type=int, default=1, help="Generated samples per utterance")
    p.add_argument("--steps", type=int, default=None, help="Euler steps (default: the model's, 10)")
    p.add_argument("--temperature", type=float, default=None, help="Noise scale, 0-1 (default: the model's, 0.5)")
    p.add_argument("--guidance", type=float, default=None, help="Classifier-free guidance (default: the model's, 2.0)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path, default=Path("predictions"))
    p.add_argument("--config", default="config.yml")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(p.parse_args())
