"""
Step 2 (quick way): download the preprocessed TaL80 speakers from Hugging Face.

    python download_data.py                       # all four speakers (about 1.2 GB)
    python download_data.py --speakers 01fi       # just one speaker (about 300 MB)

The files are saved as data/h5/{speaker}.h5 (the `h5_dir` in config.yml). They are exactly what
prepare_data.py would build from the raw corpus.
"""

from argparse import ArgumentParser
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download

from ult2mel import load_config

HF_DATASET = "ibrahimkhaliloglu/TaL80-UTI-mel-hdf5"
SPEAKERS = ["01fi", "02fe", "03mn", "04me"]

if __name__ == "__main__":
    p = ArgumentParser(description="Download preprocessed TaL80 HDF5 files from Hugging Face.")
    p.add_argument("--speakers", nargs="+", default=SPEAKERS, choices=SPEAKERS)
    p.add_argument("--config", default="config.yml")
    args = p.parse_args()

    h5_dir = Path(load_config(args.config)["data"]["h5_dir"])
    h5_dir.mkdir(parents=True, exist_ok=True)
    for speaker in args.speakers:
        target = h5_dir / f"{speaker}.h5"
        if target.exists():
            print(f"{target} already exists, skipping")
            continue
        print(f"Downloading {speaker}.h5 ...")
        cached = hf_hub_download(repo_id=HF_DATASET, filename=f"{speaker}.h5", repo_type="dataset")
        shutil.copy(cached, target)
        print(f"  -> {target}")
