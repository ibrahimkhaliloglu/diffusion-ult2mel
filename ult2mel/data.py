"""
Reading a speaker's HDF5 file, the train / validation / test split, and chunks of consecutive frames.

The split is the same as in slowfast_ult2mel (test: sessions 004-013; validation: 10 % of the rest, seed 17).
Each training example is a chunk of `chunk` consecutive frames of one utterance: their mel frames (80, chunk) and
the ultrasound frames (chunk + 24, 64, 128), i.e. 12 extra frames on each side so that every target frame has its
full 25-frame window. Past an utterance's ends the first / last ultrasound frame is repeated.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def h5_path(cfg: dict, speaker: str) -> Path:
    return Path(cfg["data"]["h5_dir"]) / f"{speaker}.h5"


def read_utterances(path: Path) -> list[tuple[str, int, int]]:
    """[(utterance name, first frame, end frame), ...] for every utterance in the file."""
    with h5py.File(path, "r") as f:
        names = [n.decode() if isinstance(n, bytes) else n for n in f["filenames"][:]]
        bounds = f["boundaries"][:]
    return [(n, int(s), int(e)) for n, (s, e) in zip(names, bounds)]


def is_test(name: str, test_sessions) -> bool:
    """Test utterances have a session number ("004" in "004_xaud") inside [lo, hi)."""
    try:
        return test_sessions[0] <= int(name.split("_")[0]) < test_sessions[1]
    except ValueError:
        return False


def split_utterances(utterances, data_cfg: dict):
    """Split by utterance (never inside one): fixed test sessions, then a seeded train / validation shuffle."""
    test = [u for u in utterances if is_test(u[0], data_cfg["test_sessions"])]
    rest = [u for u in utterances if not is_test(u[0], data_cfg["test_sessions"])]
    random.Random(data_cfg["seed"]).shuffle(rest)
    n_train = max(1, int(len(rest) * (1 - data_cfg["val_fraction"])))
    return rest[:n_train], rest[n_train:], test


def ult_frames(ult: torch.Tensor, s: int, e: int, a: int, b: int, context: int) -> torch.Tensor:
    """Ultrasound frames [a − context, b + context) of the utterance [s, e); its edge frames repeat past its ends."""
    return ult[torch.arange(a - context, b + context).clamp(s, e - 1)]


@dataclass
class SpeakerData:
    ult: torch.Tensor        # (N, 64, 128) uint8
    mel: torch.Tensor        # (N, 80) standardised with the training mean and std
    mel_mean: torch.Tensor   # (80,)
    mel_std: torch.Tensor    # (80,)
    train: list
    val: list
    test: list


def load_speaker(cfg: dict, speaker: str) -> SpeakerData:
    """The whole speaker in memory (about 0.6 GB), its split, and the mel statistics of the training frames."""
    path = h5_path(cfg, speaker)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `python download_data.py --speakers {speaker}` first.")
    train, val, test = split_utterances(read_utterances(path), cfg["data"])
    with h5py.File(path, "r") as f:
        ult = torch.from_numpy(f["ult"][:])
        mel = torch.from_numpy(f["mel"][:])
    idx = np.concatenate([np.arange(s, e) for _, s, e in train])
    train_mel = mel[idx].double()
    mel_mean = train_mel.mean(0)
    mel_std = train_mel.std(0, unbiased=False)
    mel_std[mel_std == 0] = 1.0
    mel = ((mel.double() - mel_mean) / mel_std).float()
    return SpeakerData(ult, mel, mel_mean.float(), mel_std.float(), train, val, test)


class ChunkDataset(Dataset):
    """
    Yields (ultrasound uint8 (chunk + 24, 64, 128), standardised mel (80, chunk)).

    train=True: `length` random chunks; an utterance is picked with probability proportional to its length,
                then a random start inside it.
    train=False: a fixed grid of chunks covering every utterance (the last chunk aligned to its end).
    """

    def __init__(self, sp: SpeakerData, utterances, chunk: int, context: int, train: bool, length: int = 0,
                 seed: int = 0):
        self.sp, self.chunk, self.context, self.train, self.length, self.seed = sp, chunk, context, train, length, seed
        self.utts = [(s, e) for _, s, e in utterances if e - s >= chunk]
        lens = np.array([e - s for s, e in self.utts], dtype=np.float64)
        self.weights = lens / lens.sum()
        self.grid = []
        if not train:
            for s, e in self.utts:
                starts = list(range(s, e - chunk + 1, chunk))
                if starts[-1] + chunk < e:
                    starts.append(e - chunk)
                self.grid += [(s, e, a) for a in starts]

    def __len__(self):
        return self.length if self.train else len(self.grid)

    def __getitem__(self, i):
        if self.train:
            rng = np.random.default_rng((self.seed, i))
            s, e = self.utts[rng.choice(len(self.utts), p=self.weights)]
            a = int(rng.integers(s, e - self.chunk + 1))
        else:
            s, e, a = self.grid[i]
        b = a + self.chunk
        return ult_frames(self.sp.ult, s, e, a, b, self.context), self.sp.mel[a:b].T.contiguous()


def build_loaders(cfg: dict, sp: SpeakerData, context: int, seed: int = 0):
    """Train (random chunks, max_steps × batch_size of them) and validation (fixed grid) DataLoaders."""
    t = cfg["training"]
    print(f"utterances: {len(sp.train)} train, {len(sp.val)} validation, {len(sp.test)} test")

    def loader(ds, drop_last):
        return DataLoader(ds, batch_size=t["batch_size"], shuffle=False, num_workers=t["num_workers"],
                          persistent_workers=t["num_workers"] > 0, pin_memory=torch.cuda.is_available(),
                          drop_last=drop_last)

    train = ChunkDataset(sp, sp.train, t["chunk"], context, True, t["max_steps"] * t["batch_size"], seed)
    val = ChunkDataset(sp, sp.val, t["chunk"], context, False)
    return loader(train, True), loader(val, False)
