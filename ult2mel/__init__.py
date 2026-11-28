"""3D CNN + flow-matching U-Net ultrasound-to-mel mapping on the TaL80 corpus."""

from __future__ import annotations

from pathlib import Path

import yaml


def load_config(path: str | Path = "config.yml") -> dict:
    """Read config.yml into a plain dict with the sections `data`, `model` and `training`."""
    with open(path) as f:
        return yaml.safe_load(f)
