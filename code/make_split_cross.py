"""Build leave-one-site-out splits for cross-site generalisation.

Two directions are produced:
  cross_al2yd/  train+val = Anling (AL) only, test = all Yangduo (YD)
  cross_yd2al/  train+val = Yangduo (YD) only, test = all Anling (AL)

The validation regions are carved out of the *training* site only, so early
stopping never sees the target site. Splitting stays at region level: the four
views of a region always travel together.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from config import IMAGE_DIR, LABEL_FILE, SPLIT_DIR, ensure_dirs

COLUMNS = ["image", "sample_id", "group", "region", "image_id", "location", "LAI"]


def load_master(csv_path):
    df = pd.read_csv(csv_path)[COLUMNS].copy()
    df["LAI"] = df["LAI"].astype(float)
    return df


def region_table(df):
    regions = (
        df.groupby("sample_id", as_index=False)
        .agg(group=("group", "first"), location=("location", "first"), LAI=("LAI", "first"))
    )
    regions["stratum"] = regions["location"] + "_" + regions["group"]
    return regions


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
                "lai_min": round(float(part["LAI"].min()), 3),
                "lai_max": round(float(part["LAI"].max()), 3),
                "locations": sorted(part["location"].unique().tolist()),
            }
        )
    return rows


def build(df, regions, src, dst, seed, val_frac):
    src_regions = regions[regions["location"] == src]
    dst_regions = regions[regions["location"] == dst]
    train_ids, val_ids = train_test_split(
        src_regions["sample_id"].to_numpy(),
        test_size=val_frac,
        random_state=seed,
        stratify=src_regions["stratum"].to_numpy(),
    )
    return {
        "train": set(train_ids),
        "val": set(val_ids),
        "test": set(dst_regions["sample_id"].to_numpy()),
    }


def write_split(df, assignment, out_dir, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    id_sets = []
    for name, ids in assignment.items():
        part = df[df["sample_id"].isin(ids)].copy()
        part["split"] = name
        part["image_path"] = part["image"].map(lambda n: str(IMAGE_DIR / n))
        part = part.sort_values(["sample_id", "image_id"])
        part.to_csv(out_dir / ("%s.csv" % name), index=False, encoding="utf-8-sig")
        id_sets.append(set(ids))

    overlap = (len(id_sets[0] & id_sets[1]) + len(id_sets[0] & id_sets[2])
               + len(id_sets[1] & id_sets[2]))
    covered = len(set().union(*id_sets))
    if overlap:
        raise RuntimeError("region overlap between splits: %d" % overlap)
    if covered != len(meta["all_regions"]):
        raise RuntimeError("split does not cover every region: %d/%d" % (covered, len(meta["all_regions"])))

    summary = dict(meta)
    summary["region_overlap"] = overlap
    summary["splits"] = describe(df, assignment)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build leave-one-site-out splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.15)
    args = parser.parse_args()

    ensure_dirs()
    df = load_master(LABEL_FILE)
    regions = region_table(df)
    all_ids = sorted(regions["sample_id"])

    for src, dst, tag in (("AL", "YD", "cross_al2yd"), ("YD", "AL", "cross_yd2al")):
        assignment = build(df, regions, src, dst, args.seed, args.val_frac)
        meta = {
            "protocol": "leave-one-site-out",
            "train_site": src,
            "test_site": dst,
            "seed": args.seed,
            "val_frac_of_train_site": args.val_frac,
            "all_regions": all_ids,
        }
        summary = write_split(df, assignment, SPLIT_DIR / tag, meta)
        print("== %s" % tag)
        for row in summary["splits"]:
            print("   %-6s regions=%-4d images=%-4d LAI %.2f-%.2f %s"
                  % (row["split"], row["regions"], row["images"], row["lai_min"], row["lai_max"],
                     ",".join(row["locations"])))


if __name__ == "__main__":
    main()
