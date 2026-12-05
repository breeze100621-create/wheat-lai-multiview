"""Evaluate the mixup screen against the avg-pool baseline.

Mixup exists here to reduce prediction variance, which is what drives the ~12%
output compression documented in experiments.md 5.23. So both numbers matter:
  * raw test R2 -- the usual protocol
  * calibrated test R2 -- affine map fitted on that seed's OWN validation split
    (36 regions, never trained on), applied to test. This is the honest way to
    score a change whose whole purpose is to alter the output scale.
A change that only improves the calibrated number has fixed the scale but not the
ranking; a change that improves raw as well has genuinely reduced error.
"""
import csv

import numpy as np
from scipy import stats

from config import RUNS_DIR

SEEDS = (42, 43, 44)
BASE = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44"}
ARMS = (
    ("mixup a=0.2", "mix02_s%d"),
    ("mixup a=0.4", "mix04_s%d"),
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


def score(run):
    vt = np.array([x[1] for x in read(run, "val")])
    vp = np.array([x[2] for x in read(run, "val")])
    tt = np.array([x[1] for x in read(run, "test")])
    tp = np.array([x[2] for x in read(run, "test")])
    a, b = np.polyfit(vp, vt, 1)
    q = a * tp + b
    return {
        "raw_r2": R2(tt, tp), "raw_rmse": RMSE(tt, tp),
        "cal_r2": R2(tt, q), "cal_rmse": RMSE(tt, q),
        "slope": a, "true_sd": float(tt.std(ddof=1)), "pred_sd": float(tp.std(ddof=1)),
    }


def paired(vals, label):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2 or np.allclose(v, v[0]):
        print("%-24s mean %+.4f  positive %d/%d (degenerate)" % (label, v.mean(), int((v > 0).sum()), len(v)))
        return
    t_stat, p_val = stats.ttest_1samp(v, 0.0)
    print("%-24s mean %+.4f  sd %.4f  positive %d/%d  t=%+.2f  p=%.4f"
          % (label, v.mean(), v.std(ddof=1), int((v > 0).sum()), len(v), t_stat, p_val))


def main():
    base = {sd: score(run) for sd, run in BASE.items()}

    print("=== per-arm summary (last checkpoint, basic split) ===")
    print("%-14s %-9s %-9s %-9s %-9s %-8s" % ("arm", "raw R2", "cal R2", "raw RMSE", "cal RMSE", "slope"))
    for tag, mean_row in (("baseline", {k: np.mean([base[sd][k] for sd in SEEDS]) for k in base[42]}),):
        print("%-14s %-9.4f %-9.4f %-9.4f %-9.4f %-8.3f"
              % (tag, mean_row["raw_r2"], mean_row["cal_r2"],
                 mean_row["raw_rmse"], mean_row["cal_rmse"], mean_row["slope"]))

    arms = {}
    for tag, fmt in ARMS:
        try:
            arms[tag] = {sd: score(fmt % sd) for sd in SEEDS}
        except FileNotFoundError:
            print("%-14s (not finished)" % tag)
            continue
        m = {k: np.mean([arms[tag][sd][k] for sd in SEEDS]) for k in arms[tag][42]}
        print("%-14s %-9.4f %-9.4f %-9.4f %-9.4f %-8.3f"
              % (tag, m["raw_r2"], m["cal_r2"], m["raw_rmse"], m["cal_rmse"], m["slope"]))

    for tag, _ in ARMS:
        if tag not in arms:
            continue
        a = arms[tag]
        print("\n=== paired deltas: %s - baseline ===" % tag)
        print("%-6s %-9s %-9s %-9s %-9s %-8s"
              % ("seed", "d_rawR2", "d_calR2", "d_rawRMSE", "d_calRMSE", "slope"))
        d_raw, d_cal = [], []
        for sd in SEEDS:
            dr = a[sd]["raw_r2"] - base[sd]["raw_r2"]
            dc = a[sd]["cal_r2"] - base[sd]["cal_r2"]
            d_raw.append(dr)
            d_cal.append(dc)
            print("%-6d %+-9.4f %+-9.4f %+-9.4f %+-9.4f %-8.3f"
                  % (sd, dr, dc,
                     a[sd]["raw_rmse"] - base[sd]["raw_rmse"],
                     a[sd]["cal_rmse"] - base[sd]["cal_rmse"],
                     a[sd]["slope"]))
        paired(d_raw, "raw R2")
        paired(d_cal, "calibrated R2")

        # prediction spread is the quantity mixup is supposed to change
        print("  pred_sd/true_sd: baseline %.3f -> %s %.3f"
              % (np.mean([base[sd]["pred_sd"] / base[sd]["true_sd"] for sd in SEEDS]), tag,
                 np.mean([a[sd]["pred_sd"] / a[sd]["true_sd"] for sd in SEEDS])))


if __name__ == "__main__":
    main()
