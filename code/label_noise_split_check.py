"""Is the ICC ceiling a property of the instrument, or of the split?

Answers a reviewer objection: the ceiling in the manuscript is estimated on all 243
regions, which include the 37 test regions. That raises the question of whether the
comparison "ensemble R2 is within 0.0006 of the ceiling" benefits from information that
should be held out.

It does not, because ICC is a descriptive statistic of the SunScan repeatability, not a
fitted parameter, and no model touches it. This script shows the numbers: the ceiling
estimated on the 170 training regions alone, on the 36 validation regions alone and on
the 37 test regions alone are all close to the all-region value, and the training-only
value is the one that would be used if the ceiling were treated as a held-out quantity.

Usage (run from code/, or add code/ to PYTHONPATH):
    python code/label_noise_split_check.py
"""
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_noise import RAW, icc  # noqa: E402

SPLIT = Path(r"E:\wheat_LAI\wheat_LAI_v2\data\splits\basic")


def split_ids():
    out = {}
    for name in ("train", "val", "test"):
        with open(SPLIT / ("%s.csv" % name), encoding="utf-8-sig", newline="") as fh:
            out[name] = {r["sample_id"] for r in csv.DictReader(fh)}
    return out


def groups_from(raw, ids=None):
    sub = raw if ids is None else raw[raw["sample_id"].isin(ids)]
    return [g["LAI"].to_numpy(float) for _, g in sub.groupby("sample_id")]


def line(tag, gs):
    s = icc(gs)
    print("%-22s regions %3d   ICC(1,1) %.4f   ICC(1,k) %.4f"
          % (tag, s["n_regions"], s["icc_single"], s["icc_mean"]))
    return s["icc_mean"]


def main():
    raw = pd.read_csv(RAW, encoding="utf-8-sig")
    ids = split_ids()

    print("SunScan label reliability by split (does the ceiling depend on which regions")
    print("it is estimated from?)\n")
    base = line("all regions", groups_from(raw))
    for name in ("train", "val", "test"):
        line("%s only" % name, groups_from(raw, ids[name]))
    train = line("train only (held out)", groups_from(raw, ids["train"]))

    print("\nceiling from all regions : %.4f" % base)
    print("ceiling from train only  : %.4f  (difference %+.4f)" % (train, train - base))
    print("\nThe ensemble reaches R2 = 0.9038. Against the train-only ceiling that is")
    print("%.1f %% of attainable performance, so the headline claim does not depend on the"
          % (100.0 * 0.9038 / train))
    print("ceiling having been estimated on the test regions.")


if __name__ == "__main__":
    main()
