"""
Convert a ult2mel-diffusion checkpoint (experiment d2_cfm_cnn3d_joint, PyTorch Lightning, one speaker) into this
repository's model file. Only needed to rebuild pretrained/; the weights are the EMA weights of best.ckpt.

    python scripts/convert_checkpoint.py ../ult2mel-diffusion/models/seq/d2_cfm_cnn3d_joint_01fi_s0/best.ckpt \
        pretrained/01fi.pt
"""

from __future__ import annotations

import sys
from argparse import ArgumentParser
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ult2mel import load_config  # noqa: E402
from ult2mel.model import CNN3DUNet  # noqa: E402

# Lightning model → this model. The old encoder kept the indices of a sliced nn.Sequential (conv[1:]).
RENAME = {"encoder.stems.0.": "encoder.stem.", "encoder.body.3.": "encoder.body.2.",
          "encoder.body.7.": "encoder.body.6.", "encoder.body.10.": "encoder.body.9.", "decoder.": "unet."}

if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("ckpt", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--config", default="config.yml")
    args = p.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    h = ckpt["hyper_parameters"]
    if (h["process"], h["prior"], h["encoder"].get("kind"), h["residual_scale"], h["detach_prior"]) != \
            ("cfm", "encoder", "cnn3d", False, False) or len(h["speakers"]) != 1:
        raise SystemExit("not a per-speaker d2_cfm_cnn3d_joint checkpoint")

    cfg = load_config(args.config)
    d = cfg["data"]
    model = CNN3DUNet(n_lines=d["n_lines"], n_pixels=d["n_pixels_reduced"], n_melband=d["n_melband"], **cfg["model"])
    state = {}
    for k, v in ckpt["state_dict"].items():
        if k == "r_std":
            continue
        if k in ("mel_mean", "mel_std"):
            v = v[0]  # (1 speaker, 80) → (80,)
        for old, new in RENAME.items():
            if k.startswith(old):
                k = new + k[len(old):]
                break
        state[k] = v
    model.load_state_dict(state)  # strict: every tensor must match
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out, speaker=h["speakers"][0], step=int(ckpt["global_step"]),
               source=f"ult2mel-diffusion {args.ckpt.parent.name}")
    print(f"{args.ckpt} → {args.out} (step {ckpt['global_step']}, {sum(p.numel() for p in model.parameters()):,} "
          f"parameters)")
