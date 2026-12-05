"""Pillar 2 extension: turn the sigma head into a measurement-noise predictor.

The existing 5.28 result already shows sigma tracks the per-region SunScan SEM
(Fisher-combined rho = +0.375, p < 1e-6) and that 1-sigma intervals cover 68.7%.
This script goes three steps further, all without new training:

1. sigma vs the per-region reading *standard deviation* (not only SEM), per seed and
   Fisher-combined. SEM alone is a scaled version of sd, so this is mostly a sanity
   check on the same claim expressed in the units a reader cares about.
2. Does sigma rediscover the noisy site on its own? Compare mean sigma per location
   with the actual mean reading sd per location -- the model was never told which
   site is noisy.
3. Aleatoric / epistemic split without extra training: across the 5 seeds,
   aleatoric = mean sigma, epistemic = sd of the predicted mean. Then check whether
   the two-variance sum predicts squared error better than either term alone.
"""
import csv
from pathlib import Path

import numpy as np
from scipy import stats

RUNS = Path(r"E:\wheat_LAI\wheat_LAI_v2\runs")
PRECISION = Path(r"E:\wheat_LAI\wheat_LAI_v2\data\features\region_label_precision.csv")
SEEDS = (42, 43, 44, 45, 46)


def read_pred(run):
    path = RUNS / ("noise_nll_sem_s%d" % run) / "last_test_predictions.csv"
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return {r["sample_id"]: (float(r["LAI"]), float(r["pred"]), float(r["sigma"]),
                                 r["location"]) for r in csv.DictReader(fh)}


def read_precision():
    with open(PRECISION, encoding="utf-8-sig", newline="") as fh:
        return {r["sample_id"]: (float(r["reading_sd"]), float(r["label_sem"]), r["location"])
                for r in csv.DictReader(fh)}


def fisher(rs, ns):
    """Fisher z pooling with the standard w_i = n_i - 3 weights."""
    z = np.arctanh(np.clip(np.asarray(rs, dtype=float), -0.999, 0.999))
    w = np.maximum(np.asarray(ns, dtype=float) - 3, 1)
    zc = float((z * w).sum() / w.sum())
    se = float(1.0 / np.sqrt(w.sum()))
    p = float(2 * (1 - stats.norm.cdf(abs(zc / se))))
    return float(np.tanh(zc)), se, p


def main():
    prec = read_precision()
    runs = {}
    for sd in SEEDS:
        try:
            runs[sd] = read_pred(sd)
        except FileNotFoundError:
            print("missing noise_nll_sem_s%d" % sd)

    ids = sorted(set.intersection(*[set(v) for v in runs.values()]))
    print("regions with sigma in all %d seeds: %d" % (len(runs), len(ids)))

    # ---- 1. sigma vs reading sd -------------------------------------------
    print("\n=== 1. sigma vs per-region reading sd (Spearman) ===")
    rs, ns = [], []
    for sd, d in runs.items():
        s = np.array([d[i][2] for i in ids])
        r = np.array([prec[i][0] for i in ids])
        rho, p = stats.spearmanr(s, r)
        rs.append(rho)
        ns.append(len(ids))
        print("  seed %d: rho=%+.3f  p=%.4g" % (sd, rho, p))
    rho_c, se, p_c = fisher(rs, ns)
    print("  Fisher-combined: rho=%+.3f (se %.3f) p=%.3g   positive in %d/%d seeds"
          % (rho_c, se, p_c, sum(1 for x in rs if x > 0), len(rs)))

    # ---- 2. does sigma find the noisy site? -------------------------------
    print("\n=== 2. mean sigma vs actual measurement SEM, per location ===")
    locs = np.array([prec[i][2] for i in ids])
    s_all = np.mean([[runs[sd][i][2] for i in ids] for sd in runs], axis=0)
    for L in ("AL", "YD"):
        m = locs == L
        sem = np.array([prec[i][1] for i in ids])[m]
        print("  %-2s n=%-3d mean sigma=%.3f  mean SEM=%.3f  ratio=%.2f"
              % (L, m.sum(), s_all[m].mean(), sem.mean(), s_all[m].mean() / sem.mean()))
    t, p = stats.ttest_ind(s_all[locs == "AL"], s_all[locs == "YD"])
    print("  sigma AL vs YD: t=%.2f p=%.4g" % (t, p))

    # ---- 3. aleatoric / epistemic ----------------------------------------
    print("\n=== 3. aleatoric vs epistemic (5 seeds, no extra training) ===")
    alea = np.array([np.mean([runs[sd][i][2] for sd in runs]) for i in ids])
    preds = np.array([[runs[sd][i][1] for sd in runs] for i in ids])
    epis = preds.std(axis=1)
    y = np.array([runs[SEEDS[0]][i][0] for i in ids])
    err2 = (preds.mean(axis=1) - y) ** 2
    print("  mean aleatoric sigma=%.3f   mean epistemic sd=%.3f" % (alea.mean(), epis.mean()))
    rho, p = stats.spearmanr(alea, epis)
    print("  aleatoric vs epistemic Spearman %+.3f (p=%.3g) -> %s"
          % (rho, p, "redundant" if abs(rho) > 0.8 else "independent information"))
    total_var = alea ** 2 + epis ** 2
    for name, v in (("aleatoric^2", alea ** 2), ("epistemic^2", epis ** 2), ("sum", total_var)):
        rho, p = stats.spearmanr(v, err2)
        print("  %-12s vs squared error: Spearman %+.3f (p=%.3g)" % (name, rho, p))


if __name__ == "__main__":
    main()
