"""Evaluate the three noise-aware arms.

Two separate questions, deliberately not mixed together:

1. Accuracy (std protocol). raw test R2 and validation-calibrated test R2, paired
   against the batch-8 avg-pool baseline seeds.

2. Uncertainty quality -- only meaningful for the arms with a variance head (nll,
   nll_sem). A sigma output is only worth reporting if it is *calibrated*:
     * risk-coverage: does |error| grow with sigma? (correlation)
     * coverage: is the fraction of regions within 1 sigma close to 68%?
     * z-score spread: std((pred - LAI)/sigma) should be near 1 if the sigmas are
       the right size; << 1 means over-conservative, >> 1 over-confident
     * does sigma track the *measured* SunScan repeat-measurement spread (label_sem)?
       That is the external check, and the one that makes the uncertainty meaningful
       rather than just self-consistent.
"""
import csv

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_DIR, RUNS_DIR

SEEDS = (42, 43, 44, 45, 46)
BASE = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44",
        45: "v9_effb2_seed45", 46: "v9_effb2_seed46"}
ALL_SEEDS = (42, 43, 44, 45, 46)
ARMS = (
    ("nll", "noise_nll_s%d"),
    ("nll_sem", "noise_nll_sem_s%d"),
    ("invvar", "noise_invvar_s%d"),
)
PRECISION = DATA_DIR / "features" / "region_label_precision.csv"


def available(fmt):
    """Seeds for which this arm has actually finished."""
    out = []
    for sd in ALL_SEEDS:
        if (RUNS_DIR / (fmt % sd) / "last_test_predictions.csv").exists():
            out.append(sd)
    return out


def read(run, which):
    rows = []
    with open(RUNS_DIR / run / ("last_%s_predictions.csv" % which), "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def R2(t, p):
    return 1.0 - float(((t - p) ** 2).sum()) / float(((t - t.mean()) ** 2).sum())


def RMSE(t, p):
    return float(np.sqrt(((p - t) ** 2).mean()))


def score(run):
    v = read(run, "val")
    t = read(run, "test")
    vy = np.array([float(r["LAI"]) for r in v])
    vp = np.array([float(r["pred"]) for r in v])
    ty = np.array([float(r["LAI"]) for r in t])
    tp = np.array([float(r["pred"]) for r in t])
    a, b = np.polyfit(vp, vy, 1)
    q = a * tp + b
    return {"raw": R2(ty, tp), "cal": R2(ty, q), "rmse": RMSE(ty, tp), "slope": a,
            "rows": t, "ty": ty, "tp": tp, "q": q}


def paired(vals, label):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2 or np.allclose(v, v[0]):
        print("%-24s mean %+.4f  positive %d/%d (degenerate)" % (label, v.mean(), int((v > 0).sum()), len(v)))
        return
    t, p = stats.ttest_1samp(v, 0.0)
    print("%-24s mean %+.4f  sd %.4f  positive %d/%d  t=%+.2f  p=%.4f"
          % (label, v.mean(), v.std(ddof=1), int((v > 0).sum()), len(v), t, p))


def uncertainty_report(rows, ty, tp, tag):
    """Is the predicted sigma calibrated? Uses the measured SunScan SEM as external check."""
    if "sigma" not in rows[0]:
        print("  %s: no sigma column (arm has no variance head)" % tag)
        return
    sigma = np.array([float(r["sigma"]) for r in rows])
    resid = np.abs(tp - ty)
    prec = pd.read_csv(PRECISION, encoding="utf-8-sig").set_index("sample_id")
    sem = np.array([float(prec.at[r["sample_id"], "label_sem"]) for r in rows])
    rsd = np.array([float(prec.at[r["sample_id"], "reading_sd"]) for r in rows])

    z = (tp - ty) / np.maximum(sigma, 1e-6)
    r_abs, p_abs = stats.spearmanr(sigma, resid)
    r_sem, p_sem = stats.spearmanr(sigma, sem)
    r_rsd, p_rsd = stats.spearmanr(sigma, rsd)
    cover1 = float((np.abs(tp - ty) <= sigma).mean())
    cover2 = float((np.abs(tp - ty) <= 2 * sigma).mean())

    print("  %s: sigma mean %.3f  median %.3f  range %.3f-%.3f"
          % (tag, sigma.mean(), np.median(sigma), sigma.min(), sigma.max()))
    print("     |error| vs sigma        spearman %+.3f (p=%.4f)" % (r_abs, p_abs))
    print("     sigma vs measured SEM   spearman %+.3f (p=%.4f)   <- external check"
          % (r_sem, p_sem))
    print("     sigma vs within-region SD spearman %+.3f (p=%.4f)" % (r_rsd, p_rsd))
    print("     coverage 1sigma %.1f%% (target 68.3%%), 2sigma %.1f%% (target 95.4%%)"
          % (100 * cover1, 100 * cover2))
    print("     std of z-scores %.3f (target ~1.0)" % z.std(ddof=1))


def main():
    base = {sd: score(BASE[sd]) for sd in ALL_SEEDS}
    b5 = ALL_SEEDS
    b3 = (42, 43, 44)
    print("=== accuracy: batch 8, last checkpoint ===")
    print("baseline over 5 seeds : raw %.4f  cal %.4f  RMSE %.4f  slope %.3f"
          % tuple(np.mean([base[s][k] for s in b5]) for k in ("raw", "cal", "rmse", "slope")))
    print("baseline over 3 seeds : raw %.4f  cal %.4f  RMSE %.4f  slope %.3f"
          % tuple(np.mean([base[s][k] for s in b3]) for k in ("raw", "cal", "rmse", "slope")))

    print("\n%-10s %-5s %-9s %-9s %-9s %-9s"
          % ("arm", "seeds", "raw R2", "cal R2", "raw RMSE", "slope"))
    arms = {}
    for tag, fmt in ARMS:
        seeds = available(fmt)
        if not seeds:
            print("%-10s (not finished)" % tag)
            continue
        arms[tag] = {sd: score(fmt % sd) for sd in seeds}
        print("%-10s %-5d %-9.4f %-9.4f %-9.4f %-9.4f"
              % (tag, len(seeds),
                 np.mean([arms[tag][s]["raw"] for s in seeds]),
                 np.mean([arms[tag][s]["cal"] for s in seeds]),
                 np.mean([arms[tag][s]["rmse"] for s in seeds]),
                 np.mean([arms[tag][s]["slope"] for s in seeds])))

    for tag, _ in ARMS:
        if tag not in arms:
            continue
        seeds = sorted(arms[tag])
        print("\n=== paired deltas: %s - baseline (%d seeds) ===" % (tag, len(seeds)))
        paired([arms[tag][s]["raw"] - base[s]["raw"] for s in seeds], "raw R2")
        paired([arms[tag][s]["cal"] - base[s]["cal"] for s in seeds], "calibrated R2")
        paired([arms[tag][s]["rmse"] - base[s]["rmse"] for s in seeds], "raw RMSE (neg=better)")

    for tag, _ in ARMS:
        if tag not in arms:
            continue
        print("\n=== uncertainty quality: %s ===" % tag)
        for sd in sorted(arms[tag]):
            uncertainty_report(arms[tag][sd]["rows"], arms[tag][sd]["ty"],
                               arms[tag][sd]["tp"], "seed %d" % sd)


if __name__ == "__main__":
    main()
