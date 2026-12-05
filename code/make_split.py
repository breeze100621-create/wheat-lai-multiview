"""Build a simple region-level train/val/test split.

Split unit is sample_id: the four views of one sampling region always stay in the
same subset. Splitting is stratified by "location_group" so every subset keeps the
same treatment/location mix.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from config import IMAGE_DIR, LABEL_FILE, SPLIT_DIR, ensure_dirs

COLUMNS = ["image", "sample_id", "group", "region", "image_id", "location", "LAI"]


def load_master(csv_path):
    df = pd.read_csv(csv_path)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError("label table missing columns: %s" % missing)
    df = df[COLUMNS].copy()
    df["LAI"] = df["LAI"].astype(float)
    return df


def check_regions(df):
    per_region = df.groupby("sample_id")
    bad_views = per_region["image_id"].nunique()
    bad_views = bad_views[bad_views != 4]
    if len(bad_views):
        raise RuntimeError("regions without exactly 4 views: %s" % bad_views.index.tolist()[:10])
    bad_labels = per_region["LAI"].nunique()
    bad_labels = bad_labels[bad_labels != 1]
    if len(bad_labels):
        raise RuntimeError("regions with inconsistent LAI: %s" % bad_labels.index.tolist()[:10])

    on_disk = {p.name for p in IMAGE_DIR.glob("*.jpg")}
    missing = sorted(set(df["image"]) - on_disk)
    if missing:
        raise RuntimeError("%d images referenced by labels are missing, e.g. %s" % (len(missing), missing[:5]))
    extra = sorted(on_disk - set(df["image"]))
    if extra:
        raise RuntimeError("%d images on disk have no label, e.g. %s" % (len(extra), extra[:5]))


def region_table(df):
    regions = (
        df.groupby("sample_id", as_index=False)
        .agg(group=("group", "first"), location=("location", "first"), LAI=("LAI", "first"))
    )
    regions["stratum"] = regions["location"] + "_" + regions["group"]
    return regions


def split_regions(regions, seed, val_frac, test_frac):
    holdout_frac = val_frac + test_frac
    train_ids, holdout_ids = train_test_split(
        regions["sample_id"].to_numpy(),
        test_size=holdout_frac,
        random_state=seed,
        stratify=regions["stratum"].to_numpy(),
    )
    holdout = regions[regions["sample_id"].isin(holdout_ids)]
    val_ids, test_ids = train_test_split(
        holdout["sample_id"].to_numpy(),
        test_size=test_frac / holdout_frac,
        random_state=seed,
        stratify=holdout["stratum"].to_numpy(),
    )
    return {"train": set(train_ids), "val": set(val_ids), "test": set(test_ids)}


def describe(df, assignment):
    rows = []
    for name, ids in assignment.items():
        part = df[df["sample_id"].isin(ids)]
        rows.append(
            {
                "split": name,
                "regions": int(part["sample_id"].nunique()),
                "images": int(len(part)),
                "lai_mean": round(float(part["LAI"].mean()), 4),
                "lai_std": round(float(part["LAI"].std()), 4),
                "lai_min": round(float(part["LAI"].min()), 3),
                "lai_max": round(float(part["LAI"].max()), 3),
                "locations": sorted(part["location"].unique().tolist()),
                "groups": sorted((part["location"] + "_" + part["group"]).unique().tolist()),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Create a region-level stratified split")
    parser.add_argument("--labels", default=str(LABEL_FILE))
    parser.add_argument("--out-dir", default=str(SPLIT_DIR / "basic"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    args = parser.parse_args()

    ensure_dirs()
    df = load_master(args.labels)
    check_regions(df)
    regions = region_table(df)
    assignment = split_regions(regions, args.seed, args.val_frac, args.test_frac)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    id_sets = []
    for name, ids in assignment.items():
        part = df[df["sample_id"].isin(ids)].copy()
        part["split"] = name
        part["image_path"] = part["image"].map(lambda n: str(IMAGE_DIR / n))
        part = part.sort_values(["sample_id", "image_id"])
        part.to_csv(out_dir / ("%s.csv" % name), index=False, encoding="utf-8-sig")
        id_sets.append(set(ids))

    overlap = len(id_sets[0] & id_sets[1]) + len(id_sets[0] & id_sets[2]) + len(id_sets[1] & id_sets[2])
    covered = len(set().union(*id_sets))
    if overlap or covered != len(regions):
        raise RuntimeError("split audit failed: overlap=%d covered=%d/%d" % (overlap, covered, len(regions)))

    summary = {
        "source_labels": str(args.labels),
        "seed": args.seed,
        "val_frac": args.val_frac,
        "test_frac": args.test_frac,
        "stratified_by": "location_group",
        "region_overlap": overlap,
        "regions_covered": covered,
        "splits": describe(df, assignment),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
