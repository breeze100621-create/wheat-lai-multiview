"""Ensemble over k = 1..5 seeds, raw and validation-calibrated.

Averaging more seeds only shrinks the unshared part of the prediction noise, so the
gain is expected to be small; this reports exactly how small, and how it interacts
with the output calibration from experiments.md 5.23.
"""
import csv

import numpy as np

from config import RUNS_DIR

SEEDS = (
    (42, "v9_effb2"),
    (43, "v9_effb2_seed43"),
    (44, "v9_effb2_seed44"),
    (45, "v9_effb2_seed45"),
    (46, "v9_effb2_seed46"),
)


def read(run, which):
    rows = []
    with open(RUNS_DIR / run / ("last_%s_predictions.csv" % which), "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((r["location"], float(r["LAI"]), float(r["pred"])))
    return rows


def R2(t, p):
    return 1.0 - float(((t - p) ** 2).sum()) / float(((t - t.mean()) ** 2).sum())


def RMSE(t, p):
    return float(np.sqrt(((p - t) ** 2).mean()))


def main():
    available = []
    for sd, run in SEEDS:
        try:
            read(run, "val")
        except FileNotFoundError:
            print("seed %d missing, skipped" % sd)
            continue
        available.append((sd, run))
    print("using seeds: %s" % ", ".join(str(sd) for sd, _ in available))

    print("\n%-8s %-9s %-9s %-9s %-9s %-9s %-9s"
          % ("k seeds", "raw R2", "raw RMSE", "cal R2", "cal RMSE", "AL", "YD"))
    for k in range(1, len(available) + 1):
        subset = available[:k]
        vals = [read(run, "val") for _, run in subset]
        tests = [read(run, "test") for _, run in subset]
        vt = np.array([x[1] for x in vals[0]])
        vp = np.mean([[x[2] for x in v] for v in vals], axis=0)
        tt = np.array([x[1] for x in tests[0]])
        tp = np.mean([[x[2] for x in t] for t in tests], axis=0)
        loc = np.array([x[0] for x in tests[0]])

        a, b = np.polyfit(vp, vt, 1)
        q = a * tp + b
        al = loc == "AL"
        yd = loc == "YD"
        print("%-8d %-9.4f %-9.4f %-9.4f %-9.4f %-9.4f %-9.4f"
              % (k, R2(tt, tp), RMSE(tt, tp), R2(tt, q), RMSE(tt, q),
                 R2(tt[al], q[al]), R2(tt[yd], q[yd])))

    print("\nsingle-seed spread (raw R2):")
    singles = [R2(np.array([x[1] for x in read(run, "test")]),
                  np.array([x[2] for x in read(run, "test")])) for _, run in available]
    print("  %s   mean %.4f  sd %.4f"
          % (" ".join("%.4f" % v for v in singles), np.mean(singles), np.std(singles, ddof=1)))


if __name__ == "__main__":
    main()
