"""Dataset utilities: one item = one sampling region with its four canopy views."""
import json
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import IMAGENET_MEAN, IMAGENET_STD, VIEWS


class Rotate90(object):
    """Random 90-degree rotation; keeps top-down canopy orientation plausible."""

    def __call__(self, img):
        k = random.randint(0, 3)
        return img.rotate(90 * k, expand=False)


def _pil_resampling(name):
    """Pillow moved the resampling constants into Image.Resampling in v9.1."""
    namespace = getattr(Image, "Resampling", Image)
    return getattr(namespace, name.upper())


def build_transforms(image_size, train, crop_ratio=0.92, aug_mode="preserve", resample="bilinear"):
    """Augmentation pipelines.

    "preserve" (default) keeps the quadrat scale fixed: resize to a slightly larger
    canvas, then random crop. Cropping/zooming is avoided because it changes the
    apparent canopy density and therefore contradicts the LAI label.
    "rrc" is the original RandomResizedCrop pipeline, kept only for ablation.

    resample="box" replaces bilinear downscaling with an area-average filter. LAI is
    a fractional-coverage quantity, and area averaging preserves the mean brightness
    / mean vegetation index of a downscaled pixel, whereas bilinear point sampling
    can alias fine leaf texture.
    """
    interp = _pil_resampling("box" if resample == "box" else "bilinear")
    if not train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=interp),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    if aug_mode == "rrc":        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.85, 1.18)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                Rotate90(),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    if aug_mode == "none":
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=interp),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    if aug_mode != "preserve":
        raise ValueError("unknown aug_mode: %s" % aug_mode)
    canvas = int(round(image_size / crop_ratio))
    return transforms.Compose(
        [
            transforms.Resize((canvas, canvas), interpolation=interp),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            Rotate90(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_prior_table(prior_csv):
    """Standardised per-region hand-crafted descriptors (see prior_features.py).

    Standardisation uses the mean/SD stored by prior_features.py, which were
    computed on the TRAIN split only.
    """
    table = pd.read_csv(prior_csv, index_col=0, encoding="utf-8-sig")
    stats_path = prior_csv.replace(".csv", "_stats.json")
    import os

    if not os.path.exists(stats_path):
        stats_path = os.path.join(os.path.dirname(prior_csv), "prior_stats.json")
    with open(stats_path, "r", encoding="utf-8") as fh:
        stats = json.load(fh)
    columns = stats["columns"]
    table = table[columns]
    mean = np.array([stats["mean"][c] for c in columns], dtype=np.float32)
    std = np.array([stats["std"][c] for c in columns], dtype=np.float32)
    std[std < 1e-6] = 1.0
    return (table.values.astype(np.float32) - mean) / std, table.index.tolist()


class RegionDataset(Dataset):
    def __init__(self, split_csv, image_size, train, aug_mode="preserve", prior_csv=None,
                 resample="bilinear", crop_ratio=0.92, precision_csv=None):
        frame = pd.read_csv(split_csv)
        self.transform = build_transforms(image_size, train, crop_ratio=crop_ratio,
                                          aug_mode=aug_mode, resample=resample)
        self.prior = None
        if prior_csv:
            values, index = load_prior_table(prior_csv)
            self.prior = {sid: values[i] for i, sid in enumerate(index)}
        # per-region label precision, measured from the repeated SunScan readings
        self.precision = None
        if precision_csv:
            table = pd.read_csv(precision_csv, encoding="utf-8-sig").set_index("sample_id")
            self.precision = table
        self.regions = []
        for sample_id, group in frame.groupby("sample_id", sort=True):
            group = group.sort_values("image_id")
            if len(group) != len(VIEWS):
                raise RuntimeError("%s: expected %d views, found %d" % (sample_id, len(VIEWS), len(group)))
            self.regions.append(
                {
                    "sample_id": sample_id,
                    "paths": group["image_path"].tolist(),
                    "images": group["image"].tolist(),
                    "lai": float(group["LAI"].iloc[0]),
                    "group": group["group"].iloc[0],
                    "location": group["location"].iloc[0],
                }
            )

    def __len__(self):
        return len(self.regions)

    @property
    def prior_dim(self):
        if self.prior is None:
            return 0
        return len(next(iter(self.prior.values())))

    def __getitem__(self, index):
        item = self.regions[index]
        views = [self.transform(Image.open(p).convert("RGB")) for p in item["paths"]]
        prior = self.prior[item["sample_id"]] if self.prior else np.zeros(1, dtype=np.float32)
        if self.precision is not None:
            sem = float(self.precision.at[item["sample_id"], "label_sem"])
            weight = float(self.precision.at[item["sample_id"], "weight_invvar"])
        else:
            sem, weight = 0.0, 1.0
        return {
            "views": torch.stack(views, dim=0),
            "lai": torch.tensor(item["lai"], dtype=torch.float32),
            "prior": torch.from_numpy(np.asarray(prior, dtype=np.float32)),
            "sem": torch.tensor(sem, dtype=torch.float32),
            "label_weight": torch.tensor(weight, dtype=torch.float32),
            "sample_id": item["sample_id"],
            "group": item["group"],
            "location": item["location"],
        }

    def labels(self):
        return [r["lai"] for r in self.regions]
