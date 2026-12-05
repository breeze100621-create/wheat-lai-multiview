"""Rebuild the label and precision tables from the authoritative label workbook.

Source: data/labels/source/LAI_labels.xlsx (sheet LAI标签), one row per region with
the five SunScan readings and the training label. This replaces the earlier tables
that were parsed from the instrument TXT exports: it is the workbook the authors
verified, every label in it equals the mean of its own five readings, and the
training target is unchanged.

Writes
  data/labels/readings.csv            243 x 5 = 1215 individual readings (long form)
  data/labels/LAI_labels.csv          972 image rows (4 views per region)
  data/features/region_label_precision.csv   n, mean, sd, SEM, inverse-variance weight
"""
import io

import numpy as np
import pandas as pd

from config import DATA_DIR

SRC = DATA_DIR / "labels" / "source" / "LAI_labels.xlsx"
SHEET = "LAI标签"
VIEWS = ("I1", "I2", "I3", "I4")
WEIGHT_MIN, WEIGHT_MAX = 0.25, 4.0


def main():
    df = pd.read_excel(SRC, sheet_name=SHEET, header=1)
    df.columns = ["sample_id", "group", "region", "location",
                  "r1", "r2", "r3", "r4", "r5", "label"]
    df = df.dropna(subset=["sample_id"]).copy()
    for col in df.columns:
        if col not in ("sample_id", "group", "region", "location"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["sample_id"] = df["sample_id"].astype(str).str.strip()

    readings = ["r1", "r2", "r3", "r4", "r5"]
    n_missing = int(df[readings].isna().sum().sum())
    if n_missing:
        raise SystemExit("%d readings are missing; every region must have five" % n_missing)

    # ---- guards: the workbook must be internally consistent
    mean5 = df[readings].mean(axis=1)
    off = (df["label"] - mean5).abs()
    if off.max() > 1e-6:
        raise SystemExit("%d labels are not the mean of their readings (max %.4f)"
                         % (int((off > 1e-6).sum()), off.max()))
    print("labels equal their own reading mean for all %d regions" % len(df))

    # ---- readings.csv (long form)
    long = []
    for _, row in df.iterrows():
        for i, col in enumerate(readings, 1):
            long.append(dict(sample_id=row["sample_id"], group=row["group"],
                             region=row["region"], reading_no="M%d" % i,
                             location=row["location"], LAI=float(row[col])))
    long = pd.DataFrame(long)
    out_r = DATA_DIR / "labels" / "readings.csv"
    long.to_csv(out_r, index=False, encoding="utf-8-sig")
    print("wrote %s  (%d rows, %d regions)" % (out_r, len(long), long.sample_id.nunique()))

    # ---- LAI_labels.csv (one row per image)
    img = []
    for _, row in df.iterrows():
        for v in VIEWS:
            img.append(dict(image="%s_%s_%s_%s.jpg" % (row["group"], row["region"], v, row["location"]),
                            sample_id=row["sample_id"], group=row["group"],
                            region=row["region"], image_id=v,
                            location=row["location"], LAI=float(row["label"])))
    img = pd.DataFrame(img)
    out_l = DATA_DIR / "labels" / "LAI_labels.csv"
    img.to_csv(out_l, index=False, encoding="utf-8-sig")
    print("wrote %s  (%d image rows)" % (out_l, len(img)))

    # ---- region_label_precision.csv
    sd = df[readings].std(axis=1, ddof=1)
    frame = pd.DataFrame({
        "sample_id": df["sample_id"],
        "label": df["label"],
        "n_readings": 5,
        "reading_mean": mean5,
        "reading_sd": sd,
        "location": df["location"],
    })
    frame["label_sem"] = frame["reading_sd"] / np.sqrt(frame["n_readings"])
    inv = 1.0 / frame["label_sem"].pow(2)
    inv = inv / inv.mean()
    frame["weight_invvar_raw"] = inv
    w = inv.clip(WEIGHT_MIN, WEIGHT_MAX)
    frame["weight_invvar"] = w / w.mean()

    out_p = DATA_DIR / "features" / "region_label_precision.csv"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_p, index=False, encoding="utf-8-sig")
    print("wrote %s  (%d regions)" % (out_p, len(frame)))
    print("label SEM: mean %.3f  median %.3f  max %.3f"
          % (frame.label_sem.mean(), frame.label_sem.median(), frame.label_sem.max()))


if __name__ == "__main__":
    main()
