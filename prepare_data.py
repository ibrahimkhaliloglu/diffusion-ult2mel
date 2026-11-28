"""
Step 2 (from scratch): build data/h5/{speaker}.h5 from the raw TaL80 corpus.

    python prepare_data.py --speakers 01fi
    python prepare_data.py --speakers 01fi 02fe 03mn 04me

The raw speakers must be in data/TaL80/core/{speaker}/ (the `raw_dir` in config.yml); see README.md
for the download command. You can skip this step with download_data.py.
"""

from argparse import ArgumentParser

from ult2mel import load_config
from ult2mel.preprocess import build_h5

if __name__ == "__main__":
    p = ArgumentParser(description="Preprocess raw TaL80 speakers into HDF5 files.")
    p.add_argument("--speakers", nargs="+", required=True, help="e.g. 01fi 02fe")
    p.add_argument("--config", default="config.yml")
    args = p.parse_args()

    cfg = load_config(args.config)["data"]
    for speaker in args.speakers:
        build_h5(cfg, speaker)
