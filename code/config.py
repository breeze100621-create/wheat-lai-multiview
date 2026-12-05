"""Shared paths and constants for the wheat LAI project."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
LABEL_FILE = DATA_DIR / "labels" / "LAI_labels.csv"
SPLIT_DIR = DATA_DIR / "splits"
RUNS_DIR = PROJECT_ROOT / "runs"
CONFIG_DIR = PROJECT_ROOT / "configs"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VIEWS = ("I1", "I2", "I3", "I4")


def ensure_dirs():
    for path in (SPLIT_DIR, RUNS_DIR):
        path.mkdir(parents=True, exist_ok=True)
