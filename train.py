"""
Step 4: train a 3D CNN + U-Net generator for one speaker, then score it on the test set.

    python train.py --speaker 01fi
    python train.py --speaker 01fi --max-steps 500        # a quick try

Writes to runs/cnn3d_unet_{speaker}_{date}/:
    best.pt      the best model (lowest validation flow-matching loss, EMA weights); use it with predict.py
    log.csv      train / validation losses and learning rate at every validation
"""

from __future__ import annotations

import csv
import datetime
import math
import random
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ult2mel import load_config
from ult2mel.data import build_loaders, load_speaker
from ult2mel.inference import score
from ult2mel.model import CNN3DUNet
from ult2mel.training import EMA, validate


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_factor(step: int, warmup: int, max_steps: int) -> float:
    """Linear warm-up, then a cosine from 1 down to 0.1 at max_steps."""
    if step < warmup:
        return (step + 1) / warmup
    done = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done))


def main(args) -> None:
    cfg = load_config(args.config)
    t = cfg["training"]
    if args.max_steps:
        t["max_steps"] = args.max_steps
    device = args.device
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    # ---------------------------------------------------------------- model and data
    d = cfg["data"]
    model = CNN3DUNet(n_lines=d["n_lines"], n_pixels=d["n_pixels_reduced"], n_melband=d["n_melband"], **cfg["model"])
    sp = load_speaker(cfg, args.speaker)
    train_dl, val_dl = build_loaders(cfg, sp, model.half, seed=args.seed)
    model.mel_mean.copy_(sp.mel_mean)
    model.mel_std.copy_(sp.mel_std)
    model.to(device)
    n_enc, n_unet = (sum(p.numel() for p in m.parameters()) for m in (model.encoder, model.unet))
    print(f"model: 3D CNN + U-Net, {n_enc + n_unet:,} parameters (encoder {n_enc:,}, U-Net {n_unet:,}), "
          f"device: {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, t["warmup"], t["max_steps"]))
    ema = EMA(model, t["ema_decay"])

    run_dir = Path(t["output_dir"]) / f"cnn3d_unet_{args.speaker}_{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "train_loss", "train_mu_mse", "train_flow", "val_flow", "val_mu_mse", "val_mse",
                     "val_gv", "learning_rate"])

    # ---------------------------------------------------------------- training loop (step based)
    best, bad, step = float("inf"), 0, 0
    sums, n_sum = np.zeros(3), 0
    use_bf16 = device.startswith("cuda")
    model.train()
    for ult, mel in train_dl:
        ult, mel = ult.to(device, non_blocking=True), mel.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss, mu_mse, flow = model.loss(ult, mel)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip"])
        optimizer.step()
        scheduler.step()
        ema.update(model)
        sums += [loss.item(), mu_mse.item(), flow.item()]
        n_sum, step = n_sum + 1, step + 1

        if step % t["val_every"] == 0 or step == t["max_steps"]:
            v = validate(ema.ema_model, val_dl, device)
            lr = optimizer.param_groups[0]["lr"]
            tr = sums / n_sum
            sums[:], n_sum = 0, 0
            writer.writerow([step, *tr, v["flow"], v["mu_mse"], v["mse"], v["gv"], lr])
            log.flush()
            note = ""
            if v["flow"] < best:
                best, bad = v["flow"], 0
                ema.ema_model.save(run_dir / "best.pt", speaker=args.speaker, step=step, val_flow=v["flow"])
                note = "  <- saved best.pt"
            else:
                bad += 1
            print(f"step {step:5d} | train loss {tr[0]:.4f} | val flow {v['flow']:.4f} | val μ MSE {v['mu_mse']:.4f}"
                  f" | val MSE {v['mse']:.4f} | val GV {v['gv']:.2f} | lr {lr:.1e}{note}", flush=True)
            if bad >= t["patience"]:
                print(f"No improvement for {bad} validations, stopping.")
                break
            model.train()
    log.close()

    # ---------------------------------------------------------------- test the best model
    best_model = CNN3DUNet.load(run_dir / "best.pt", device=device)
    s = score(best_model, sp, sp.test, samples=args.test_samples)
    print(f"\nbest validation flow loss: {best:.4f}")
    print(f"test MSE (generated):      {s['mse']:.4f}   (standardised mel, sessions 004-013, "
          f"{args.test_samples} samples per utterance)")
    print(f"test MSE (encoder μ):      {s['mu_mse']:.4f}")
    print(f"test GV:                   {s['gv']:.3f}    (1 = as varied as real speech)")
    print(f"model saved to:            {run_dir / 'best.pt'}")


if __name__ == "__main__":
    p = ArgumentParser(description="Train a 3D CNN + flow-matching U-Net ultrasound-to-mel model for one speaker.")
    p.add_argument("--speaker", required=True, help="01fi, 02fe, 03mn or 04me")
    p.add_argument("--max-steps", type=int, default=None, help="Override the maximum number of training steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-samples", type=int, default=3, help="Generated samples per test utterance for the score")
    p.add_argument("--config", default="config.yml")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(p.parse_args())
