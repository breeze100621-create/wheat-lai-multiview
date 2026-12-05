# -*- coding: utf-8 -*-
"""Compare the measurement-noise-anchored variance head against four alternatives.

The claim under test is that anchoring the predicted sigma to the measured standard error
of the repeated readings is what makes sigma meaningful. That claim is only testable if
there are rival estimators, so this script puts five on the same footing:

  1. anchored heteroscedastic head   (the method; lambda = 0.1, 5 seeds)
  2. unanchored heteroscedastic head (lambda = 0, 3 seeds)
  3. deep ensemble                   (seed dispersion; epistemic only, 5 seeds)
  4. split conformal, normalised     (distribution-free wrapper around the anchored sigma)
  5. split conformal, plain          (distribution-free, no model scale)

MC dropout is added by code/mc_dropout_eval.py and picked up here if its CSV exists.

Every method is assessed on the same fixed test split (37 regions) with the same labels.
Metrics: coverage of the nominal 1-sigma and 2-sigma intervals, mean interval width,
Spearman correlation between the predicted per-region uncertainty and the measured
standard error of the repeated readings, and the ratio of mean predicted uncertainty to
mean measured standard error.

Usage:  python code/analyze_uq_baselines.py
Outputs: printed table + results/uq_comparison.json
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"E:\wheat_LAI\wheat_LAI_v2")
RUNS = ROOT / "runs"
PRECISION = ROOT / "data" / "features" / "region_label_precision.csv"

ANCHORED = {42: "noise_nll_sem_s42", 43: "noise_nll_sem_s43", 44: "noise_nll_sem_s44",
            45: "noise_nll_sem_s45", 46: "noise_nll_sem_s46"}
UNANCHORED = {42: "noise_nll_s42", 43: "noise_nll_s43", 44: "noise_nll_s44"}


def rows(run, split):
    with open(RUNS / run / ("last_%s_predictions.csv" % split),
              encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def load(run, split):
    out = {}
    for r in rows(run, split):
        d = {"id": r["sample_id"], "loc": r["location"],
             "y": float(r["LAI"]), "p": float(r["pred"])}
        if "sigma" in r and r["sigma"]:
            d["s"] = float(r["sigma"])
        out[r["sample_id"]] = d
    return out


def conformal_q(resid, level):
    """Finite-sample split-conformal quantile."""
    n = len(resid)
    k = int(np.ceil((n + 1) * level))
    k = min(max(k, 1), n)
    return float(np.sort(resid)[k - 1])


def boot_ci(a, b, n_boot=5000, seed=42):
    """Region bootstrap 95 % interval for a Spearman correlation."""
    rng = np.random.default_rng(seed)
    n = len(a)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(idx)) < 5:
            continue
        r = stats.spearmanr(a[idx], b[idx])[0]
        if not np.isnan(r):
            vals.append(r)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate(name, ids, mu, sd, y, sem, out):
    """Record coverage, width and the correlation with measured label precision."""
    sd = np.asarray(sd, float)
    z = (y - mu) / sd
    cov1 = float((np.abs(z) <= 1.0).mean())
    cov2 = float((np.abs(z) <= 1.96).mean())
    rho, p = stats.spearmanr(sd, sem)
    lo, hi = boot_ci(sd, sem)
    rec = {"method": name, "coverage_1sd": cov1, "coverage_2sd": cov2,
           "mean_width_1sd": float(2 * sd.mean()), "mean_width_2sd": float(2 * 1.96 * sd.mean()),
           "spearman_vs_sem": float(rho), "p_vs_sem": float(p),
           "rho_ci_low": lo, "rho_ci_high": hi,
           "sigma_over_sem": float(sd.mean() / sem.mean()),
           "z_sd": float(z.std(ddof=1)), "z_mean": float(z.mean())}
    out.append(rec)
    return rec


def main():
    prec = pd.read_csv(PRECISION, encoding="utf-8-sig").set_index("sample_id")
    ref = load(ANCHORED[42], "test")
    ids = sorted(ref)
    y = np.array([ref[s]["y"] for s in ids])
    sem = np.array([float(prec.loc[s, "label_sem"]) for s in ids])
    table = []

    # ---- 1. anchored head, averaged over seeds
    test = {sd: load(run, "test") for sd, run in ANCHORED.items()}
    val = {sd: load(run, "val") for sd, run in ANCHORED.items()}
    mu = np.array([np.mean([test[sd][s]["p"] for sd in ANCHORED]) for s in ids])
    sg = np.array([np.mean([test[sd][s]["s"] for sd in ANCHORED]) for s in ids])
    evaluate("anchored heteroscedastic head (ours)", ids, mu, sg, y, sem, table)

    # ---- 2. unanchored head
    utest = {sd: load(run, "test") for sd, run in UNANCHORED.items()}
    umu = np.array([np.mean([utest[sd][s]["p"] for sd in UNANCHORED]) for s in ids])
    usg = np.array([np.mean([utest[sd][s]["s"] for sd in UNANCHORED]) for s in ids])
    evaluate("unanchored heteroscedastic head (lambda=0)", ids, umu, usg, y, sem, table)

    # ---- 3. deep ensemble: seed dispersion as the uncertainty
    per = np.array([[test[sd][s]["p"] for s in ids] for sd in ANCHORED])
    evaluate("deep ensemble (seed dispersion, epistemic only)", ids,
             per.mean(0), per.std(0, ddof=1), y, sem, table)

    # ---- 4. split conformal on the anchored sigma (calibrated on validation)
    def normalised_q(val_dict, level):
        r = []
        for s, d in val_dict.items():
            r.append(abs(d["y"] - d["p"]) / d["s"])
        return conformal_q(np.array(r), level)

    v_ids = sorted(next(iter(val.values())))
    v_mu = np.array([np.mean([val[sd][s]["p"] for sd in ANCHORED]) for s in v_ids])
    v_sg = np.array([np.mean([val[sd][s]["s"] for sd in ANCHORED]) for s in v_ids])
    val_norm = {s: {"y": next(iter(val.values()))[s]["y"], "p": m, "s": q}
                for s, m, q in zip(v_ids, v_mu, v_sg)}
    q1 = normalised_q(val_norm, 0.6827)
    q2 = normalised_q(val_norm, 0.9545)
    rec = {"method": "split conformal, normalised by sigma", "mean_width_1sd": 0.0,
           "mean_width_2sd": 0.0}
    z1 = np.abs((y - mu) / (q1 * sg))
    rec["coverage_1sd"] = float((z1 <= 1.0).mean())
    z2 = np.abs((y - mu) / (q2 * sg))
    rec["coverage_2sd"] = float((z2 <= 1.0).mean())
    rec["mean_width_1sd"] = float(2 * q1 * sg.mean())
    rec["mean_width_2sd"] = float(2 * q2 * sg.mean())
    rho, p = stats.spearmanr(sg, sem)
    ci_lo, ci_hi = boot_ci(sg, sem)
    rec.update({"spearman_vs_sem": float(rho), "p_vs_sem": float(p),
                "rho_ci_low": ci_lo, "rho_ci_high": ci_hi,
                "sigma_over_sem": float(q1 * sg.mean() / sem.mean()),
                "z_sd": float(((y - mu) / (q1 * sg)).std(ddof=1)),
                "z_mean": float(((y - mu) / (q1 * sg)).mean()),
                "note": "q1=%.3f q2=%.3f" % (q1, q2)})
    table.append(rec)

    # ---- 5. plain split conformal (no model scale)
    v_res = np.array([abs(val_norm[s]["y"] - val_norm[s]["p"]) for s in v_ids])
    r1 = conformal_q(v_res, 0.6827)
    r2 = conformal_q(v_res, 0.9545)
    table.append({"method": "split conformal, plain", "coverage_1sd":
                  float((np.abs(y - mu) <= r1).mean()),
                  "coverage_2sd": float((np.abs(y - mu) <= r2).mean()),
                  "mean_width_1sd": float(2 * r1), "mean_width_2sd": float(2 * r2),
                  "spearman_vs_sem": 0.0, "p_vs_sem": 1.0, "sigma_over_sem": 0.0,
                  "rho_ci_low": 0.0, "rho_ci_high": 0.0,
                  "z_sd": float("nan"), "z_mean": float("nan"),
                  "note": "constant width r1=%.3f r2=%.3f" % (r1, r2)})

    # ---- 6. MC dropout, if available
    mc_path = RUNS / "noise_nll_sem_s42" / "mc_dropout_test.csv"
    if mc_path.exists():
        mc = {r["sample_id"]: r for r in
              csv.DictReader(open(mc_path, encoding="utf-8-sig", newline=""))}
        mmu = np.array([float(mc[s]["mean"]) for s in ids])
        msg = np.array([float(mc[s]["sd"]) for s in ids])
        evaluate("MC dropout (30 stochastic passes)", ids, mmu, msg, y, sem, table)

    # ---- paired region bootstrap: anchored minus unanchored ranking fidelity
    # The comparison the paper reports is a difference of two Spearman correlations
    # on the same 37 regions, so the interval has to resample regions, not seeds.
    rng = np.random.default_rng(42)
    n = len(ids)
    diffs = []
    for _ in range(5000):
        idx = rng.integers(0, n, n)
        if len(np.unique(sg[idx])) < 3:
            continue
        ra = stats.spearmanr(sg[idx], sem[idx])[0]
        ru = stats.spearmanr(usg[idx], sem[idx])[0]
        if np.isnan(ra) or np.isnan(ru):
            continue
        diffs.append(ra - ru)
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # The point estimate is the observed difference on the full 37 regions; the
    # bootstrap supplies only the interval, so report both rather than the
    # bootstrap mean, which differs from the observed value in the second decimal.
    observed = stats.spearmanr(sg, sem)[0] - stats.spearmanr(usg, sem)[0]
    print("\npaired region bootstrap (B=%d, seed 42, %d draws kept):"
          % (5000, len(diffs)))
    print("  observed anchored minus unanchored rho : %+.3f" % observed)
    print("  95 %% interval on that difference        : %+.3f to %+.3f"
          % (lo, hi))
    print("  bootstrap mean of the difference       : %+.3f" % float(np.mean(diffs)))

    # ---- report
    print("%-46s %7s %7s %8s %8s %7s %s" %
          ("method", "cov1sd", "cov2sd", "width1", "width2", "rho_SEM", "95% interval"))
    print("-" * 110)
    for r in table:
        print("%-46s %7.3f %7.3f %8.3f %8.3f %7.3f  [%+.3f, %+.3f]"
              % (r["method"], r["coverage_1sd"], r["coverage_2sd"],
                 r["mean_width_1sd"], r["mean_width_2sd"], r["spearman_vs_sem"],
                 r["rho_ci_low"], r["rho_ci_high"]))
    print("\nnominal coverage: 0.683 (1 sd) and 0.950 (1.96 sd)")
    print("mean measured label SEM on these regions: %.3f" % sem.mean())
    for r in table:
        if "note" in r:
            print("  %-44s %s" % (r["method"], r["note"]))

    out = ROOT / "results" / "uq_comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"table": table, "mean_sem": float(sem.mean()),
                   "n_regions": len(ids)}, fh, indent=1, ensure_ascii=False)
    print("\nwrote %s" % out)


if __name__ == "__main__":
    main()
