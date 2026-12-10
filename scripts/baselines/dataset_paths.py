"""Shared local dataset location for the experiment scripts."""
import os
from pathlib import Path


def default_cloud_path():
    override = os.environ.get("GENAI_DATASET_DIR")
    if override:
        return Path(override)
    relocated = Path(r"D:\genai\cloud")
    if os.name == "nt" and relocated.is_dir():
        return relocated
    return Path(__file__).resolve().parent / "cloud"
