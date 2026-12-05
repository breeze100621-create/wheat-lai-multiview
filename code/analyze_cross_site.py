"""Attribute the cross-site failure: LAI-range extrapolation vs appearance shift.

A leave-one-site-out model scores R2 well below zero. Before blaming "the image
appearance does not transfer", check the simpler explanation: the training site and
the test site do not cover the same LAI range, so part of the test set is pure
extrapolation.

For each direction we re-score the target site (a) on all regions and (b) only on
regions whose LAI falls inside the training site's observed range. If the restricted
score recovers sharply, the failure is extrapolation, not domain shift.
"""
import csv
from pathlib import Path

import numpy as np
from scipy import stats

RUNS = Path(r"E:\wheat_LAI\wheat_LAI_v2\runs")
SPLITS = Path(r"E:\wheat_LAI\wheat_LAI_v2\data\splits")

DIRS = {"AL->YD": "cross_al2yd", "YD->AL": "cross_yd2al"}
RUNS_BY_DIR = {k: ["%s_s%d" % (v, sd) for sd in (42, 43, 44)] for k, v in DIRS.items()}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def train_range(tag):
    rows = read_csv(SPLITS / tag / "train.csv")
    lai = np.array([float(r["LAI"]) for r in rows])
    return float(lai.min()), float(lai.max())


def R2(y, p):
    return 1.0 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def main():
    print("%-8s %-5s %7s %7s %7s %7s %7s %7s" % (
        "dir", "seed", "n_all", "R2_all", "r_all", "n_in", "R2_in", "r_in"))
    for direction, tag in DIRS.items():
        lo, hi = train_range(tag)
        print("\n-- %s (train LAI range %.2f-%.2f)" % (direction, lo, hi))
        rows_all = []
        for run in RUNS_BY_DIR[direction]:
            path = RUNS / run / "last_test_predictions.csv"
            if not path.exists():
                print("   %s missing" % run)
                continue
            rows = read_csv(path)
            y = np.array([float(r["LAI"]) for r in rows])
            p = np.array([float(r["pred"]) for r in rows])
            mask = (y >= lo) & (y <= hi)
            r_all = float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 else np.nan
            r_in = float(np.corrcoef(y[mask], p[mask])[0, 1]) if mask.sum() > 2 else np.nan
            print("   %-16s %7d %7.3f %7.3f %7d %7.3f %7.3f" % (
                run.split("_")[-1], len(y), R2(y, p), r_all, mask.sum(), R2(y[mask], p[mask]), r_in))
            rows_all.append((y, p))
        if rows_all:
            ys = [x[0] for x in rows_all]
            ps = [x[1] for x in rows_all]
            # mean over seeds of per-seed restricted score
            print("   mean R2_all %.3f | mean R2_in %.3f" % (
                np.mean([R2(y, p) for y, p in rows_all]),
                np.mean([R2(y[(y >= lo) & (y <= hi)], p[(y >= lo) & (y <= hi)]) for y, p in rows_all])))


if __name__ == "__main__":
    main()
