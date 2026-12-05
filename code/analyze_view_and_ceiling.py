"""View-attention diagnostics and ceiling-normalised R2, from saved predictions.

Two free analyses that need no training:

(1) Pillar 3a -- how the 4-view attention behaves. Every prediction CSV stores the
    four fusion weights w1..w4, so we can ask which viewing angle the network trusts,
    whether that differs between the two sites, and whether a confident region is one
    where the views agree.

(2) Pillar 4 -- ceiling-normalised R2, R2_ratio = R2 / ICC(1,5), where ICC(1,5) is
    the label-reliability ceiling from code/label_noise.py (see experiments.md 5.27).
    A raw R2 of 0.74 for Yangduo looks poor next to a raw 0.92 for Anling, but
    relative to their ceilings they are 95% and 99%. This is the metric the paper
    should report, and it costs nothing to compute.
"""
import csv
from pathlib import Path

import numpy as np
from scipy import stats

RUNS = Path(r"E:\wheat_LAI\wheat_LAI_v2\runs")

# ICC(1,5) ceilings, reproduced by code/label_noise.py (experiments.md 5.27.2)
CEILING = {"all": 0.9182, "AL": 0.9423, "YD": 0.7724}

BASE = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44",
        45: "v9_effb2_seed45", 46: "v9_effb2_seed46"}
VIEWS = ("w1", "w2", "w3", "w4")


def read(run, which="test"):
    rows = []
    with open(RUNS / run / ("last_%s_predictions.csv" % which), encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "loc": r["location"], "group": r["group"],
                "y": float(r["LAI"]), "p": float(r["pred"]),
                "w": np.array([float(r[k]) for k in VIEWS]),
            })
    return rows


def R2(y, p):
    return 1.0 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def pillar4():
    print("=== Pillar 4: ceiling-normalised R2 (R2 / ICC(1,5)) ===")
    print("%-6s %-8s %8s %8s %8s" % ("seed", "subset", "R2", "ceiling", "ratio"))
    per_seed = {}
    for sd, run in BASE.items():
        rows = read(run)
        loc = np.array([r["loc"] for r in rows])
        y = np.array([r["y"] for r in rows])
        p = np.array([r["p"] for r in rows])
        vals = {"all": R2(y, p)}
        for L in ("AL", "YD"):
            m = loc == L
            vals[L] = R2(y[m], p[m])
        per_seed[sd] = vals
    for sd, vals in per_seed.items():
        for k in ("all", "AL", "YD"):
            print("%-6d %-8s %8.4f %8.4f %7.1f%%" % (sd, k, vals[k], CEILING[k], 100 * vals[k] / CEILING[k]))
    print("\n5-seed mean:")
    for k in ("all", "AL", "YD"):
        v = [per_seed[sd][k] for sd in per_seed]
        print("  %-4s R2 %.4f +- %.4f  ratio %.1f%%" % (k, np.mean(v), np.std(v, ddof=1),
                                                       100 * np.mean(v) / CEILING[k]))


def pillar3():
    print("\n=== Pillar 3a: 4-view attention weights ===")
    for sd, run in BASE.items():
        rows = read(run)
        W = np.array([r["w"] for r in rows])
        loc = np.array([r["loc"] for r in rows])
        err = np.abs(np.array([r["p"] for r in rows]) - np.array([r["y"] for r in rows]))
        print("\nseed %d  mean w = %s  (sum %.3f)" % (sd, np.round(W.mean(0), 4), W.sum(1).mean()))
        for L in ("AL", "YD"):
            m = loc == L
            print("   %-2s n=%-3d mean w = %s" % (L, m.sum(), np.round(W[m].mean(0), 4)))
        # per-view weight entropy: high entropy = views trusted equally
        ent = -(W * np.log(np.clip(W, 1e-12, None))).sum(1) / np.log(4)
        print("   normalised attention entropy mean %.3f (1.0 = all views equal)" % ent.mean())
        for i in range(4):
            rho, pval = stats.spearmanr(W[:, i], err)
            print("   w%d vs |error| Spearman %+.3f (p=%.3f)" % (i + 1, rho, pval))
        # does the preferred view differ between sites?
        t, pval = stats.ttest_ind(W[loc == "AL", 0], W[loc == "YD", 0])
        print("   w1 AL vs YD t-test p=%.4f" % pval)


if __name__ == "__main__":
    pillar4()
    pillar3()
