"""Build region-level 5-fold splits for out-of-fold (OOF) evaluation.

For each fold k:
    test  = fold k (~20% of the 243 regions)
    val   = 15% of the remaining regions  (used only for monitoring / early stop)
    train = the rest

Splitting is stratified by "location_group" so every fold keeps the same
treatment/location mix. The four views of a region always stay together.

Output: data/splits/cv5/fold{k}/{train,val,test}.csv and data/splits/cv5/summary.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from config import IMAGE_DIR, LABEL_FILE, SPLIT_DIR
from make_split import check_regions, load_master, region_table

COLUMNS = ["image", "sample_id", "group", "region", "image_id", "location", "LAI"]


def write_split(df, ids, name, out_dir):
    part = df[df["sample_id"].isin(ids)].copy()
    part["split"] = name
    part["image_path"] = part["image"].map(lambda n: str(IMAGE_DIR / n))
    part = part.sort_values(["sample_id", "image_id"])
    part.to_csv(out_dir / ("%s.csv" % name), index=False, encoding="utf-8-sig")
    return part


def describe(part):
    return {
        "regions": int(part["sample_id"].nunique()),
        "images": int(len(part)),
        "lai_mean": round(float(part["LAI"].mean()), 4),
        "lai_std": round(float(part["LAI"].std()), 4),
        "lai_min": round(float(part["LAI"].min()), 3),
        "lai_max": round(float(part["LAI"].max()), 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Create region-level 5-fold splits")
    parser.add_argument("--labels", default=str(LABEL_FILE))
    parser.add_argument("--out-dir", default=str(SPLIT_DIR / "cv5"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.15)
    args = parser.parse_args()

    df = load_master(args.labels)
    check_regions(df)
    regions = region_table(df)
    regions = regions.sort_values("sample_id").reset_index(drop=True)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    out_root = Path(args.out_dir)
    summary = {
        "source_labels": str(args.labels),
        "seed": args.seed,
        "folds": args.folds,
        "stratified_by": "location_group",
        "regions_total": int(len(regions)),
        "fold_detail": [],
    }

    seen_test = []
    for fold, (rest_idx, test_idx) in enumerate(skf.split(regions, regions["stratum"]), start=1):
        fold_dir = out_root / ("fold%d" % fold)
        fold_dir.mkdir(parents=True, exist_ok=True)

        rest = regions.iloc[rest_idx]
        train_ids, val_ids = train_test_split(
            rest["sample_id"].to_numpy(),
            test_size=args.val_frac,
            random_state=args.seed + fold,
            stratify=rest["stratum"].to_numpy(),
        )
        test_ids = regions.iloc[test_idx]["sample_id"].to_numpy()

        parts = {
            "train": write_split(df, set(train_ids), "train", fold_dir),
            "val": write_split(df, set(val_ids), "val", fold_dir),
            "test": write_split(df, set(test_ids), "test", fold_dir),
        }
        id_sets = {k: set(v["sample_id"]) for k, v in parts.items()}
        overlap = (
            len(id_sets["train"] & id_sets["val"])
            + len(id_sets["train"] & id_sets["test"])
            + len(id_sets["val"] & id_sets["test"])
        )
        if overlap:
            raise RuntimeError("fold %d has region overlap %d" % (fold, overlap))
        seen_test.extend(sorted(id_sets["test"]))

        summary["fold_detail"].append(
            {"fold": fold, "splits": {k: describe(v) for k, v in parts.items()}}
        )
        print(
            "fold %d: train=%d val=%d test=%d"
            % (fold, len(id_sets["train"]), len(id_sets["val"]), len(id_sets["test"]))
        )

    if len(seen_test) != len(set(seen_test)) or len(seen_test) != len(regions):
        raise RuntimeError("OOF audit failed: %d test regions, %d unique, %d expected"
                           % (len(seen_test), len(set(seen_test)), len(regions)))
    summary["oof_regions"] = len(seen_test)

    with open(out_root / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print("each region is a test region exactly once: %d regions" % len(seen_test))
    print("saved -> %s" % out_root)


if __name__ == "__main__":
    main()
