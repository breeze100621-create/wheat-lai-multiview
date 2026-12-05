"""Verdict on the GeM pooling family, basic split, batch 8, 3 seeds, last checkpoint.

Compares three variants against the avg-pool baseline, all differing only in the
pooling head:
  * gem_p3   -- GeM with p=3 (learnable, init 3)
  * gemp6    -- GeM with p=6 (stronger push towards max, targets sparse canopies)
  * gemcov   -- GeM p=3 with greenness-weighted (G-R) spatial cells

Reports raw test R2 and the validation-calibrated R2, plus Anling/Yangduo splits.
Yangduo is the bottleneck (17 test regions, narrow LAI range), so its paired delta
is the number that matters.
"""
import csv

import numpy as np
from scipy import stats

from config import RUNS_DIR

SEEDS = (42, 43, 44)
BASE = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44"}
ARMS = {
    "gem_p3": {sd: "basic_b2_gem_s%d" % sd for sd in SEEDS},
    "gemp6": {sd: "basic_b2_gemp6_s%d" % sd for sd in SEEDS},
    "gemcov": {sd: "basic_b2_gemcov_s%d" % sd for sd in SEEDS},
}


def read(run, which):
    rows = []
    path = RUNS_DIR / run / ("last_%s_predictions.csv" % which)
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((r["location"], float(r["LAI"]), float(r["pred"])))
    return rows


def R2(t, p):
    return 1.0 - float(((t - p) ** 2).sum()) / float(((t - t.mean()) ** 2).sum())


def RMSE(t, p):
    return float(np.sqrt(((p - t) ** 2).mean()))


def score(run):
    v = read(run, "val")
    t = read(run, "test")
    vt = np.array([x[1] for x in v])
    vp = np.array([x[2] for x in v])
    tt = np.array([x[1] for x in t])
    tp = np.array([x[2] for x in t])
    loc = np.array([x[0] for x in t])
    a, b = np.polyfit(vp, vt, 1)
    q = a * tp + b
    al, yd = loc == "AL", loc == "YD"
    return {
        "raw": R2(tt, tp), "cal": R2(tt, q),
        "rmse": RMSE(tt, tp), "al": R2(tt[al], tp[al]), "yd": R2(tt[yd], tp[yd]),
        "cal_yd": R2(tt[yd], q[yd]),
    }


def paired(vals, label):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2 or np.allclose(v, v[0]):
        print("%-24s mean %+.4f  positive %d/%d  (degenerate)" % (label, v.mean(), int((v > 0).sum()), len(v)))
        return
    t_stat, p_val = stats.ttest_1samp(v, 0.0)
    print("%-24s mean %+.4f  sd %.4f  positive %d/%d  t=%+.2f  p=%.4f"
          % (label, v.mean(), v.std(ddof=1), int((v > 0).sum()), len(v), t_stat, p_val))


def main():
    base = {sd: score(BASE[sd]) for sd in SEEDS}

    print("=== baseline (avg pool), 3-seed mean +- sd, last checkpoint ===")
    keys = ("raw", "cal", "rmse", "al", "yd", "cal_yd")
    for k in keys:
        vals = [base[sd][k] for sd in SEEDS]
        print("  %-8s %.4f +- %.4f" % (k, np.mean(vals), np.std(vals, ddof=1)))

    for name, runs in ARMS.items():
        try:
            arm = {sd: score(runs[sd]) for sd in SEEDS}
        except FileNotFoundError as exc:
            print("\n### %s: MISSING RUN (%s)" % (name, exc))
            continue
        print("\n=== %s ===" % name)
        for k in keys:
            vals = [arm[sd][k] for sd in SEEDS]
            print("  %-8s %.4f +- %.4f" % (k, np.mean(vals), np.std(vals, ddof=1)))
        print("  per-seed: " + "  ".join(
            "s%d raw=%.4f AL=%.4f YD=%.4f" % (sd, arm[sd]["raw"], arm[sd]["al"], arm[sd]["yd"])
            for sd in SEEDS))
        print("  paired vs baseline:")
        paired([arm[sd]["raw"] - base[sd]["raw"] for sd in SEEDS], "overall R2")
        paired([arm[sd]["cal"] - base[sd]["cal"] for sd in SEEDS], "R2 calibrated")
        paired([arm[sd]["al"] - base[sd]["al"] for sd in SEEDS], "Anling R2")
        paired([arm[sd]["yd"] - base[sd]["yd"] for sd in SEEDS], "Yangduo R2")
        paired([arm[sd]["cal_yd"] - base[sd]["cal_yd"] for sd in SEEDS], "Yangduo R2 calibrated")


if __name__ == "__main__":
    main()
