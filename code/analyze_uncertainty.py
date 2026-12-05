"""Uncertainty quality for the two variance-head arms, and what it buys in practice.

Three questions the summary script does not answer:

1. Combine the three per-seed correlations properly (Fisher z) instead of eyeballing
   them. nll = sigma learned from residuals alone; nll_sem = sigma additionally
   supervised by the measured SunScan SEM. The gap is the contribution of the
   repeated readings.
2. Calibration of the predictive interval: 1-sigma coverage should be ~68.3%.
3. Selective prediction: if the model may abstain where its own sigma is largest,
   how much does the error drop on what it keeps? R2 falls mechanically when the
   retained subset narrows in LAI, so RMSE and normalised RMSE are the fair columns.
"""
import csv

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_DIR, RUNS_DIR

SEEDS = (42, 43, 44)
ALL_SEEDS = (42, 43, 44, 45, 46)
ARMS = (("nll", "noise_nll_s%d"), ("nll_sem", "noise_nll_sem_s%d"))
BASE_RUNS = ("v9_effb2", "v9_effb2_seed43", "v9_effb2_seed44",
             "v9_effb2_seed45", "v9_effb2_seed46")
PRECISION = DATA_DIR / "features" / "region_label_precision.csv"


def available(fmt):
    """Seeds for which this arm has a finished run."""
    return [sd for sd in ALL_SEEDS
            if (RUNS_DIR / (fmt % sd) / "last_test_predictions.csv").exists()]


def read(run):
    with open(RUNS_DIR / run / "last_test_predictions.csv", "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def fisher_combine(rhos, ns):
    """Combine independent correlations on the Fisher z scale."""
    zs = np.arctanh(np.clip(np.asarray(rhos, dtype=float), -0.999, 0.999))
    w = np.asarray(ns, dtype=float) - 3.0
    z = float((zs * w).sum() / w.sum())
    se = 1.0 / np.sqrt(w.sum())
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z / se)))
    return float(np.tanh(z)), float(z / se), float(p)


def main():
    prec = pd.read_csv(PRECISION, encoding="utf-8-sig").set_index("sample_id")

    print("=" * 88)
    print("1. Does sigma track the MEASURED SunScan spread?  (Fisher-combined over all available seeds)")
    print("=" * 88)
    for tag, fmt in ARMS:
        rhos, ns = [], []
        for sd in available(fmt):
            rows = read(fmt % sd)
            sigma = np.array([float(r["sigma"]) for r in rows])
            sem = np.array([float(prec.at[r["sample_id"], "label_sem"]) for r in rows])
            rho, _ = stats.spearmanr(sigma, sem)
            rhos.append(rho)
            ns.append(len(rows))
        r_comb, z, p = fisher_combine(rhos, ns)
        print("  %-9s per-seed rho %s   combined rho=%+.3f  z=%+.2f  p=%.6f"
              % (tag, " ".join("%+.3f" % r for r in rhos), r_comb, z, p))

    print("\n" + "=" * 88)
    print("2. Calibration of the predictive interval (targets 68.3% / 95.4%)")
    print("=" * 88)
    print("  %-9s %-5s %-9s %-9s %-10s %-8s" % ("arm", "seed", "1-sigma", "2-sigma", "mean sigma", "std z"))
    for tag, fmt in ARMS:
        for sd in available(fmt):
            rows = read(fmt % sd)
            ty = np.array([float(r["LAI"]) for r in rows])
            tp = np.array([float(r["pred"]) for r in rows])
            sigma = np.array([float(r["sigma"]) for r in rows])
            z = (tp - ty) / np.maximum(sigma, 1e-6)
            print("  %-9s %-5d %-9.1f %-9.1f %-10.3f %-8.3f"
                  % (tag, sd,
                     100.0 * float((np.abs(tp - ty) <= sigma).mean()),
                     100.0 * float((np.abs(tp - ty) <= 2.0 * sigma).mean()),
                     sigma.mean(), z.std(ddof=1)))

    print("\n" + "=" * 88)
    print("3. Selective prediction: keep the regions the model is most confident about")
    print("=" * 88)
    for tag, fmt in ARMS:
        print("\n  %s" % tag)
        print("  %-7s %-5s %-9s %-11s %-9s %-10s"
              % ("keep", "n", "RMSE", "normRMSE", "R2", "mean sigma"))
        for frac in (1.0, 0.8, 0.6, 0.4):
            rm, nrm, r2, ns, sg = [], [], [], [], []
            for sd in available(fmt):
                rows = read(fmt % sd)
                ty = np.array([float(r["LAI"]) for r in rows])
                tp = np.array([float(r["pred"]) for r in rows])
                sigma = np.array([float(r["sigma"]) for r in rows])
                k = max(int(round(frac * len(rows))), 3)
                idx = np.argsort(sigma)[:k]
                t, p = ty[idx], tp[idx]
                rmse = float(np.sqrt(((p - t) ** 2).mean()))
                rm.append(rmse)
                nrm.append(rmse / max(float(t.std(ddof=1)), 1e-6))
                r2.append(1.0 - float(((t - p) ** 2).sum()) / float(((t - t.mean()) ** 2).sum()))
                ns.append(k)
                sg.append(float(sigma[idx].mean()))
            print("  %-7.0f%% %-5d %-9.4f %-11.4f %-9.4f %-10.3f"
                  % (100 * frac, ns[0], np.mean(rm), np.mean(nrm), np.mean(r2), np.mean(sg)))

    print("\n  Reference: baseline (no sigma) normalised RMSE on all 37 regions")
    for run in BASE_RUNS:
        rows = read(run)
        ty = np.array([float(r["LAI"]) for r in rows])
        tp = np.array([float(r["pred"]) for r in rows])
        print("    %-18s %.4f" % (run, np.sqrt(((tp - ty) ** 2).mean()) / ty.std(ddof=1)))

    print("\n" + "=" * 88)
    print("4. Flagging the least reliable 30% of regions")
    print("=" * 88)
    base_abs = []
    for run in BASE_RUNS:
        rows = read(run)
        ty = np.array([float(r["LAI"]) for r in rows])
        tp = np.array([float(r["pred"]) for r in rows])
        base_abs.append(float(np.abs(tp - ty).mean()))
    print("  baseline: mean |error| over all regions %.3f" % np.mean(base_abs))
    overall_sem = np.mean([float(prec.at[r["sample_id"], "label_sem"])
                           for r in read(ARMS[1][1] % 42)])
    print("  reference: overall mean measured SEM %.3f" % overall_sem)
    for tag, fmt in ARMS:
        f_sem, r_sem, f_err, r_err = [], [], [], []
        for sd in available(fmt):
            rows = read(fmt % sd)
            sigma = np.array([float(r["sigma"]) for r in rows])
            ty = np.array([float(r["LAI"]) for r in rows])
            tp = np.array([float(r["pred"]) for r in rows])
            sem = np.array([float(prec.at[r["sample_id"], "label_sem"]) for r in rows])
            k = int(round(0.3 * len(rows)))
            order = np.argsort(sigma)
            top, rest = order[-k:], order[:-k]
            f_sem.append(sem[top].mean())
            r_sem.append(sem[rest].mean())
            f_err.append(float(np.abs(tp - ty)[top].mean()))
            r_err.append(float(np.abs(tp - ty)[rest].mean()))
        print("  %-9s least-confident 30%%: measured SEM %.3f (rest %.3f)   "
              "|error| %.3f (rest %.3f)"
              % (tag, np.mean(f_sem), np.mean(r_sem), np.mean(f_err), np.mean(r_err)))


if __name__ == "__main__":
    main()
