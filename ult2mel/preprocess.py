"""
Raw TaL80 recordings -> one HDF5 file per speaker, with ultrasound and mel frames aligned 1:1.

Every TaL80 recording has three files with the same name:
    {name}.ult    raw ultrasound (uint8, frames x 64 scan lines x 842 pixels)
    {name}.param  ultrasound settings (frame rate, time of the first frame, ...)
    {name}.wav    audio

The output file {speaker}.h5 contains:
    /ult         (N, 64, 128)  uint8    ultrasound frames, resized to 128 pixels per scan line
    /mel         (N, 80)       float32  log-mel frame for each ultrasound frame
    /boundaries  (R, 2)        int64    [start, end) frame range of each utterance
    /filenames   (R,)          str      utterance name, e.g. "004_xaud"
"""

from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np
import scipy.signal as sps
import soundfile as sf
import torch
from tqdm import tqdm


def read_ult(path: Path, n_lines: int, n_pixels: int) -> np.ndarray:
    """Raw ultrasound file -> (frames, n_lines, n_pixels) uint8."""
    raw = np.fromfile(path, dtype=np.uint8)
    n_frames = len(raw) // (n_lines * n_pixels)
    return raw[: n_frames * n_lines * n_pixels].reshape(n_frames, n_lines, n_pixels)


def read_param(path: Path) -> dict:
    """TaL .param file ("Key=value" lines) -> {key: value}."""
    params = {}
    for line in Path(path).read_text().splitlines():
        key, sep, rest = line.partition("=")
        parts = rest.split()
        if sep and parts:
            try:
                params[key.strip()] = float(parts[0])
            except ValueError:
                params[key.strip()] = parts[0]
    return params


def read_wav(path: Path, sample_rate: int) -> np.ndarray:
    """Mono waveform at `sample_rate`."""
    wav, sr = sf.read(path, always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != sample_rate:
        wav = sps.resample(wav, round(len(wav) * sample_rate / sr))
    return wav


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Slaney-style mel filterbank (as in librosa and HiFi-GAN), shape (n_mels, n_fft // 2 + 1)."""
    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        mel = 3.0 * f / 200.0
        log_part = f >= 1000.0
        return np.where(log_part, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), mel)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        f = 200.0 * m / 3.0
        return np.where(m >= 15.0, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), f)

    fft_freqs = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    lower = (fft_freqs[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None])
    upper = (edges[2:, None] - fft_freqs[None, :]) / (edges[2:, None] - edges[1:-1, None])
    fb = np.maximum(0.0, np.minimum(lower, upper))
    fb *= (2.0 / (edges[2:] - edges[:-2]))[:, None]  # Slaney normalisation: equal area per band
    return fb.astype(np.float32)


def compute_mel(wav: np.ndarray, cfg: dict, hop: int) -> np.ndarray:
    """Log-mel spectrogram on HiFi-GAN's scale, shape (frames, n_melband)."""
    x = torch.from_numpy(wav).float()[None]
    x = torch.nn.functional.pad(x, (cfg["n_fft"] // 2, cfg["n_fft"] // 2), mode="reflect")[0]
    spec = torch.stft(x, n_fft=cfg["n_fft"], hop_length=hop, win_length=cfg["win_size"],
                      window=torch.hann_window(cfg["win_size"]), center=False, return_complex=True).abs()
    fb = torch.from_numpy(mel_filterbank(cfg["sample_rate"], cfg["n_fft"], cfg["n_melband"], cfg["fmin"], cfg["fmax"]))
    return torch.log(torch.clamp(fb @ spec, min=1e-5)).T.numpy()


def process_recording(stem: Path, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """One recording -> (ultrasound uint8 (N, 64, 128), log-mel float32 (N, 80)) with the same N."""
    ult = read_ult(stem.with_suffix(".ult"), cfg["n_lines"], cfg["n_pixels"])
    params = read_param(stem.with_suffix(".param"))
    wav = read_wav(stem.with_suffix(".wav"), cfg["sample_rate"])
    fps, start = params["FramesPerSec"], params["TimeInSecsOfFirstFrame"]

    # The audio starts before the ultrasound: cut it so both streams start at the first ultrasound frame
    ult = ult[: int((len(wav) / cfg["sample_rate"] - start) * fps)]
    wav = wav[int(start * cfg["sample_rate"]):]

    ult = np.stack([cv2.resize(frame, (cfg["n_pixels_reduced"], cfg["n_lines"]), interpolation=cv2.INTER_CUBIC)
                    for frame in ult])
    mel = compute_mel(wav, cfg, hop=int(cfg["sample_rate"] / fps))  # one mel frame per ultrasound frame
    n = min(len(ult), len(mel))
    return ult[:n].astype(np.uint8), mel[:n].astype(np.float32)


def build_h5(cfg: dict, speaker: str) -> Path:
    """Preprocess all aud / xaud / spo recordings of one speaker into {h5_dir}/{speaker}.h5."""
    speaker_dir = Path(cfg["raw_dir"]) / speaker
    stems = sorted(p.with_suffix("") for p in speaker_dir.glob("*.ult") if p.stem.endswith(("aud", "spo")))
    if not stems:
        raise FileNotFoundError(f"No *aud.ult or *spo.ult files in {speaker_dir}. Did you download the speaker?")

    ults, mels, boundaries, names, cursor = [], [], [], [], 0
    for stem in tqdm(stems, desc=f"Preprocessing {speaker}"):
        try:
            ult, mel = process_recording(stem, cfg)
        except Exception as exc:  # a few TaL recordings are incomplete; skip them
            print(f"  skipped {stem.name}: {exc}")
            continue
        ults.append(ult)
        mels.append(mel)
        boundaries.append((cursor, cursor + len(ult)))
        names.append(stem.name)
        cursor += len(ult)

    out = Path(cfg["h5_dir"]) / f"{speaker}.h5"
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        f.create_dataset("ult", data=np.concatenate(ults), chunks=(1, cfg["n_lines"], cfg["n_pixels_reduced"]),
                         compression="gzip", compression_opts=4)
        f.create_dataset("mel", data=np.concatenate(mels), chunks=(1, cfg["n_melband"]),
                         compression="gzip", compression_opts=4)
        f.create_dataset("boundaries", data=np.array(boundaries, dtype=np.int64))
        f.create_dataset("filenames", data=names, dtype=h5py.string_dtype("utf-8"))
    print(f"  {speaker}: {len(names)} utterances, {cursor:,} frames -> {out}")
    return out
