"""Hand-crafted canopy descriptors used as an auxiliary input branch.

For every canopy image we compute a small set of physically interpretable
descriptors (vegetation colour indices, brightness/shadow statistics, texture
energy). They are then aggregated over the four views of a region (mean and SD)
so the regression head can combine them with the CNN feature.

Only image-derived quantities are used -- treatment group and location are
deliberately excluded, since both are correlated with the label through the
experimental design and would leak the answer.

Outputs (under data/features/):
    prior_image_features.csv   one row per image
    prior_region_features.csv  one row per sample_id (mean/SD over 4 views)
    prior_stats.json           per-feature mean/SD computed on the TRAIN split
"""
import json

import numpy as np
import pandas as pd
from PIL import Image

from config import DATA_DIR, IMAGE_DIR

FEATURE_DIR = DATA_DIR / "features"
WORK_SIZE = 384


def _indices(rgb):
    """rgb: (H, W, 3) float array in [0, 1]."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    total = r + g + b + 1e-6
    rn, gn, bn = r / total, g / total, b / total
    exg = 2 * gn - rn - bn
    gli = (2 * g - r - b) / (2 * g + r + b + 1e-6)
    vari = (g - r) / (g + r - b + 1e-6)
    ngrdi = (g - r) / (g + r + 1e-6)
    tgi = -0.5 * (190 * (r - g) - 120 * (r - b))
    return {
        "exg": exg,
        "gli": gli,
        "vari": vari,
        "ngrdi": ngrdi,
        "tgi": tgi,
    }


def image_features(path):
    img = Image.open(path).convert("RGB").resize((WORK_SIZE, WORK_SIZE), Image.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    gray = rgb.mean(axis=2)
    sat = 1.0 - rgb.min(axis=2) / (rgb.max(axis=2) + 1e-6)

    feats = {}
    for name, arr in _indices(rgb).items():
        feats["%s_mean" % name] = float(arr.mean())
        feats["%s_std" % name] = float(arr.std())
    feats["exg_green_frac"] = float((_indices(rgb)["exg"] > 0.05).mean())

    feats["bright_mean"] = float(gray.mean())
    feats["bright_std"] = float(gray.std())
    feats["shadow_frac"] = float((gray < 0.25).mean())
    feats["highlight_frac"] = float((gray > 0.80).mean())
    feats["sat_mean"] = float(sat.mean())
    feats["sat_std"] = float(sat.std())

    # texture: gradient energy and Laplacian variance (leaf-edge density proxy)
    gy, gx = np.gradient(gray)
    feats["grad_mean"] = float(np.sqrt(gx ** 2 + gy ** 2).mean())
    lap = (
        np.roll(gray, 1, 0) + np.roll(gray, -1, 0) + np.roll(gray, 1, 1) + np.roll(gray, -1, 1) - 4 * gray
    )
    feats["lap_var"] = float(lap.var())
    return feats


def main():
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(DATA_DIR / "labels" / "LAI_labels.csv", encoding="utf-8-sig")

    rows = []
    for i, record in enumerate(labels.itertuples(index=False), start=1):
        path = IMAGE_DIR / record.image
        row = {"image": record.image, "sample_id": record.sample_id}
        row.update(image_features(path))
        rows.append(row)
        if i % 100 == 0:
            print("processed %d / %d images" % (i, len(labels)))

    image_df = pd.DataFrame(rows)
    image_df.to_csv(FEATURE_DIR / "prior_image_features.csv", index=False, encoding="utf-8-sig")

    value_cols = [c for c in image_df.columns if c not in ("image", "sample_id")]
    grouped = image_df.groupby("sample_id")[value_cols]
    region = grouped.mean()
    region.columns = ["mean_" + c for c in region.columns]
    region_std = grouped.std().fillna(0.0)
    region_std.columns = ["sd_" + c for c in region_std.columns]
    region = region.join(region_std)
    region.index.name = "sample_id"
    region.to_csv(FEATURE_DIR / "prior_region_features.csv", encoding="utf-8-sig")

    train_ids = pd.read_csv(DATA_DIR / "splits" / "basic" / "train.csv", encoding="utf-8-sig")["sample_id"]
    train_rows = region.loc[sorted(set(train_ids))]
    stats = {
        "columns": list(region.columns),
        "mean": train_rows.mean().round(6).to_dict(),
        "std": train_rows.std().replace(0.0, 1.0).round(6).to_dict(),
        "n_train_regions": int(len(train_rows)),
    }
    with open(FEATURE_DIR / "prior_stats.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)

    print("images=%d regions=%d features=%d" % (len(image_df), len(region), len(region.columns)))
    print("saved -> %s" % FEATURE_DIR)


if __name__ == "__main__":
    main()
