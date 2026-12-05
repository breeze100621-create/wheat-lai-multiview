"""Paired analysis for the GeM / coverage-pooling sweep on the basic split.

All arms run at batch 8, 384 px, 3 seeds, last checkpoint, so they are directly
comparable to the avg-pool baseline (v9_effb2*). Yangduo is reported separately
from Anling: it is the narrow-range site that every capacity-adding change so far
has hurt, so a pooled average hides the effect that matters.
"""
import json

import numpy as np
from scipy import stats

from config import RUNS_DIR

SEEDS = (42, 43, 44)

BASE = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44"}

ARMS = (
    ("gem p=3", "basic_b2_gem_s%d"),
    ("gem p=6", "basic_b2_gemp6_s%d"),
    ("gem cov", "basic_b2_gemcov_s%d"),
)


def load(run):
    with open(RUNS_DIR / run / "metrics.json", "r", encoding="utf-8-sig") as fh:
        return json.load(fh)["last"]["test"]


def per_seed(run_fmt):
    out = {}
    for sd in SEEDS:
        t = load(run_fmt % sd)
        out[sd] = {
            "R2": t["R2"],
            "RMSE": t["RMSE"],
            "AL": t["per_location"]["AL"]["R2"],
            "YD": t["per_location"]["YD"]["R2"],
        }
    return out


def paired(vals, label):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2:
        print("%-20s insufficient seeds" % label)
        return
    if np.allclose(v, v[0]):
        # zero variance: t-test undefined, report the sign count only
        print("%-20s mean %+.4f  sd 0.0000  positive %d/%d  (constant)"
              % (label, v.mean(), int((v > 0).sum()), len(v)))
        return
    t, p = stats.ttest_1samp(v, 0.0)
    try:
        _, p_w = stats.wilcoxon(v)
    except ValueError:
        p_w = float("nan")
    print("%-20s mean %+.4f  sd %.4f  positive %d/%d  t=%+.2f  p=%.4f  wilcoxon p=%.4f"
          % (label, v.mean(), v.std(ddof=1), int((v > 0).sum()), len(v), t, p, p_w))


def main():
    base = {}
    for sd in SEEDS:
        t = load(BASE[sd])
        base[sd] = {
            "R2": t["R2"],
            "RMSE": t["RMSE"],
            "AL": t["per_location"]["AL"]["R2"],
            "YD": t["per_location"]["YD"]["R2"],
        }

    print("=== 3-seed mean +- sd, basic split, batch 8, last checkpoint ===")
    print("%-12s %-17s %-9s %-9s %-9s" % ("arm", "overall R2", "RMSE", "AL", "YD"))
    r2 = np.array([base[sd]["R2"] for sd in SEEDS])
    rm = np.array([base[sd]["RMSE"] for sd in SEEDS])
    al = np.array([base[sd]["AL"] for sd in SEEDS])
    yd = np.array([base[sd]["YD"] for sd in SEEDS])
    print("%-12s %.4f +- %.4f  %-9.4f %-9.4f %-9.4f"
          % ("baseline", r2.mean(), r2.std(ddof=1), rm.mean(), al.mean(), yd.mean()))

    results = {}
    for tag, fmt in ARMS:
        try:
            arm = per_seed(fmt)
        except FileNotFoundError:
            print("%-12s (not finished)" % tag)
            continue
        results[tag] = arm
        r2a = np.array([arm[sd]["R2"] for sd in SEEDS])
        rma = np.array([arm[sd]["RMSE"] for sd in SEEDS])
        ala = np.array([arm[sd]["AL"] for sd in SEEDS])
        yda = np.array([arm[sd]["YD"] for sd in SEEDS])
        print("%-12s %.4f +- %.4f  %-9.4f %-9.4f %-9.4f"
              % (tag, r2a.mean(), r2a.std(ddof=1), rma.mean(), ala.mean(), yda.mean()))

    for tag, _ in ARMS:
        if tag not in results:
            continue
        arm = results[tag]
        print("\n=== paired deltas: %s - baseline ===" % tag)
        print("%-6s %-9s %-9s %-9s %-9s %-9s"
              % ("seed", "base_R2", "arm_R2", "dR2", "dAL", "dYD"))
        d_r2, d_al, d_yd = [], [], []
        for sd in SEEDS:
            dr2 = arm[sd]["R2"] - base[sd]["R2"]
            dal = arm[sd]["AL"] - base[sd]["AL"]
            dyd = arm[sd]["YD"] - base[sd]["YD"]
            d_r2.append(dr2)
            d_al.append(dal)
            d_yd.append(dyd)
            print("%-6d %-9.4f %-9.4f %+-9.4f %+-9.4f %+-9.4f"
                  % (sd, base[sd]["R2"], arm[sd]["R2"], dr2, dal, dyd))
        paired(d_r2, "overall R2")
        paired(d_al, "Anling R2")
        paired(d_yd, "Yangduo R2")


if __name__ == "__main__":
    main()
