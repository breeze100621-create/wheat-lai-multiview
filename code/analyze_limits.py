# -*- coding: utf-8 -*-
"""Three analyses that turn the label-reliability result into a method.

M1  error budget       -- split observed MSE into irreducible label noise and addressable
                          model error, per site, and place the 14 negative ablations inside
                          that budget.
M2  reading-level      -- validate the predictive distribution against every individual
    validation            reading instead of against region means, and quantify the R2
                          inflation caused by averaging k readings into one label.
M3  measurement design -- invert Spearman-Brown: attainable R2 as a function of readings
                          per region, and the marginal value of one more reading, per site.

Two label subsets are reported throughout. For 189 of the 243 regions the supervised label
is exactly the mean of the five readings; for the remaining 54 the value was overridden
after manual review of the field records, so their label is not a reading mean and ICC over
them mixes two different noise processes.

Predictions come from either the fixed test split (5-seed ensemble, n=37, the manuscript's
headline substrate) or the already-computed out-of-fold predictions (n=243).

Usage:  python code/analyze_limits.py
Outputs: printed report + results/limit_analysis.json
"""
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"E:\wheat_LAI\wheat_LAI_v2")
RAW_LAI = ROOT / "data" / "labels" / "readings.csv"
RAW_IMG = Path(r"E:\wheat_LAI\raw_images")
RUNS = ROOT / "runs"
SPLITS = ROOT / "data" / "splits" / "basic"
PRECISION = ROOT / "data" / "features" / "region_label_precision.csv"

BASE_RUNS = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44",
             45: "v9_effb2_seed45", 46: "v9_effb2_seed46"}
OOF_RUN = "cv_effb2"

RESULTS = {}


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def mse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(((y - p) ** 2).mean())


def icc(groups):
    n_i = np.array([len(g) for g in groups], float)
    means = np.array([g.mean() for g in groups])
    k = len(groups)
    grand = means.mean()
    ss_b = float((n_i * (means - grand) ** 2).sum())
    ss_w = float(sum(((g - g.mean()) ** 2).sum() for g in groups))
    df_b, df_w = k - 1, int((n_i - 1).sum())
    msb, msw = ss_b / df_b, ss_w / df_w
    n0 = (n_i.sum() - (n_i ** 2).sum() / n_i.sum()) / (k - 1)
    return {"n": k, "k_bar": float(n_i.mean()),
            "icc1": float((msb - msw) / (msb + (n0 - 1) * msw)),
            "icc_k": float((msb - msw) / msb),
            "msb": float(msb), "msw": float(msw),
            "var_between": float(max((msb - msw) / n0, 1e-12))}


def icc_at(rho1, k):
    return k * rho1 / (1.0 + (k - 1) * rho1)


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_ensemble():
    per = {sd: {r["sample_id"]: r for r in read_rows(RUNS / run / "last_test_predictions.csv")}
           for sd, run in BASE_RUNS.items()}
    sids = sorted(next(iter(per.values())).keys())
    label = np.array([float(per[42][s]["LAI"]) for s in sids])
    ens = np.array([np.mean([float(per[sd][s]["pred"]) for sd in BASE_RUNS]) for s in sids])
    single = float(np.mean([r2(label, [float(per[sd][s]["pred"]) for s in sids])
                            for sd in BASE_RUNS]))
    return sids, label, ens, single


def oof_predictions():
    rows = read_rows(RUNS / OOF_RUN / "oof_predictions.csv")
    return ([r["sample_id"] for r in rows],
            np.array([float(r["LAI"]) for r in rows]),
            np.array([float(r["pred"]) for r in rows]))


def label_policy():
    raw = pd.read_csv(RAW_LAI, encoding="utf-8-sig")
    groups = {sid: x["LAI"].to_numpy(float) for sid, x in raw.groupby("sample_id")}
    lab = {}
    for sp in ("train", "val", "test"):
        for r in read_rows(SPLITS / ("%s.csv" % sp)):
            lab[r["sample_id"]] = float(r["LAI"])
    clean = {s: abs(lab[s] - groups[s].mean()) < 1e-9 for s in groups}
    print("label policy: %d of %d regions have label == reading mean (%d exceptions)"
          % (sum(clean.values()), len(clean), len(clean) - sum(clean.values())))
    RESULTS["label_policy"] = {"n_clean": int(sum(clean.values())), "n_total": len(clean)}
    return groups, lab, clean


def field_audit():
    pat = re.compile(r"IMG_(\d{8})_(\d{6})")
    rows = []
    for p in RAW_IMG.rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg"):
            m = pat.search(p.name)
            if m:
                rows.append((m.group(1), m.group(2)))
    rows.sort()
    order = [("YD", "CK2"), ("YD", "AD1"), ("YD", "CK1"), ("YD", "AD2"),
             ("AL", "AD5"), ("AL", "CK5"), ("AL", "AD3"), ("AL", "CK3"), ("AL", "CK1")]
    out = []
    for gi, (site, grp) in enumerate(order):
        chunk = rows[gi * 108:(gi + 1) * 108]
        if not chunk:
            continue
        (d0, t0), (d1, t1) = chunk[0], chunk[-1]
        out.append({"stratum": "%s_%s" % (site, grp), "date": d0,
                    "start": "%s:%s" % (t0[:2], t0[2:4]),
                    "end": "%s:%s" % (t1[:2], t1[2:4]), "n": len(chunk)})
    print("\n" + "=" * 78)
    print("Acquisition schedule recovered from the raw image filenames")
    print("=" * 78)
    print("%-8s %-10s %-7s %-7s %s" % ("stratum", "date", "start", "end", "images"))
    for r in out:
        print("%-8s %-10s %-7s %-7s %d" % (r["stratum"], r["date"], r["start"], r["end"], r["n"]))
    RESULTS["field_audit"] = out


def m1(substrate, sids, y, pred, per_seed, clean_mask):
    print("\n" + "=" * 78)
    print("M1  Error budget  [%s, n=%d]" % (substrate, len(sids)))
    print("=" * 78)
    prec = pd.read_csv(PRECISION, encoding="utf-8-sig").set_index("sample_id")
    sem2 = np.array([prec.loc[s, "label_sem"] ** 2 for s in sids])
    v_obs = float(y.var(ddof=1))
    s_mean = float(sem2.mean())
    gap = 1.0 - r2(y, pred)
    irr = s_mean / v_obs
    addr = gap - irr
    print("observed label variance V_obs      %.4f" % v_obs)
    print("mean squared label SEM             %.4f" % s_mean)
    print("attainable R2 on these regions     %.4f" % (1.0 - irr))
    print("observed R2                        %.4f%s"
          % (r2(y, pred), "" if per_seed is None else "  (per-seed mean %.4f)" % per_seed))
    print("  observed gap                     %.4f  (%.4f MSE)" % (gap, gap * v_obs))
    print("  irreducible label noise          %.4f  (%.4f MSE)   %.1f%% of the gap"
          % (irr, s_mean, 100 * irr / gap))
    print("  addressable model error          %.4f  (%.4f MSE)   %.1f%% of the gap"
          % (addr, addr * v_obs, 100 * addr / gap))

    locs = np.array([prec.loc[s, "location"] for s in sids])
    per_site = {}
    for L in ("AL", "YD"):
        m = locs == L
        if m.sum() < 5:
            continue
        v, p = y[m], pred[m]
        vo, sm = float(v.var(ddof=1)), float(sem2[m].mean())
        g = 1.0 - r2(v, p)
        per_site[L] = {"n": int(m.sum()), "V_obs": vo, "mean_sem2": sm,
                       "ceiling": 1.0 - sm / vo, "R2": r2(v, p), "gap": g,
                       "irreducible": sm / vo, "addressable": g - sm / vo,
                       "addressable_mse": (g - sm / vo) * vo,
                       "irreducible_frac": (sm / vo) / g if g else float("nan")}
        print("  %-3s n=%3d  R2 %.4f  ceiling %.4f  irreducible %.1f%%  addressable %.4f "
              "(%.4f MSE)" % (L, m.sum(), r2(v, p), 1.0 - sm / vo, 100 * (sm / vo) / g,
                              g - sm / vo, (g - sm / vo) * vo))

    clean = {}
    if clean_mask.sum() >= 5:
        v, p = y[clean_mask], pred[clean_mask]
        vo, sm = float(v.var(ddof=1)), float(sem2[clean_mask].mean())
        g = 1.0 - r2(v, p)
        clean = {"n": int(clean_mask.sum()), "R2": r2(v, p), "ceiling": 1.0 - sm / vo,
                 "gap": g, "addressable": g - sm / vo}
        print("  clean-label subset n=%d  R2 %.4f  ceiling %.4f  addressable %.4f"
              % (clean_mask.sum(), r2(v, p), 1.0 - sm / vo, g - sm / vo))

    RESULTS.setdefault("m1", {})[substrate] = {
        "n": len(sids), "V_obs": v_obs, "mean_sem2": s_mean, "ceiling": 1.0 - irr,
        "R2": r2(y, pred), "per_seed_mean_R2": per_seed, "gap": gap,
        "irreducible": irr, "addressable": addr, "irreducible_frac": irr / gap,
        "per_site": per_site, "clean": clean}
    return addr * v_obs


def m1_ablations(addressable_mse):
    abl = [("GeM pooling, p = 3", -0.0127, -0.1186),
           ("GeM pooling, p = 6", -0.0124, -0.1032),
           ("greenness-weighted generalised mean", -0.0049, -0.1099),
           ("spatial attention", -0.0070, None),
           ("CNN + transformer branch", -0.0225, -0.0747),
           ("partial fine-tuning (2 stages)", -0.0190, None),
           ("multiple-instance coverage pooling", -0.0263, -0.0207),
           ("GroupNorm in place of BatchNorm", None, None),
           ("low-frequency FFT branch", -0.0099, -0.0366),
           ("second-order (bilinear) pooling", -0.0132, -0.0096),
           ("stride-16 pyramid branch", -0.0107, -0.0256),
           ("deformable convolution", -0.0423, -0.0318),
           ("weight averaging (EMA)", -0.0022, -0.0116),
           ("self-supervised pre-training (SimCLR)", -0.0086, -0.1094)]
    print("\nthe 14 ablations placed inside the budget (delta MSE = -delta R2 x V_obs):")
    tab, pcts = [], []
    for name, d_all, d_yd in abl:
        if d_all is None:
            tab.append({"name": name, "dR2": None})
            print("  %-38s did not converge -> undetermined" % name)
            continue
        d_mse = -d_all * V_OBS
        pct = 100.0 * d_mse / addressable_mse
        pcts.append(pct)
        tab.append({"name": name, "dR2": d_all, "dYd": d_yd, "dMSE": d_mse, "pct": pct})
        print("  %-38s dR2 %+.4f   dMSE %+.4f   %+6.1f%% of the addressable error"
              % (name, d_all, d_mse, pct))
    print("  ---- median %+.1f %%, all positive (MSE increased) ----" % float(np.median(pcts)))
    RESULTS["m1"]["ablations"] = tab
    RESULTS["m1"]["ablation_median_pct"] = float(np.median(pcts))


def m2(substrate, sids, y, pred, groups):
    print("\n" + "=" * 78)
    print("M2  Reading-level validation  [%s]" % substrate)
    print("=" * 78)
    prec = pd.read_csv(PRECISION, encoding="utf-8-sig").set_index("sample_id")
    keep = [i for i, s in enumerate(sids) if len(groups.get(s, [])) >= 4]
    sids = [sids[i] for i in keep]
    y, pred = y[keep], pred[keep]

    sem2 = np.array([prec.loc[s, "label_sem"] ** 2 for s in sids])
    locs = np.array([prec.loc[s, "location"] for s in sids])
    # model-error variance by moment matching, estimated separately per site: a single
    # global value would understate model error at the harder site and overstate it here
    m2_err = max(mse(y, pred) - float(sem2.mean()), 0.0)
    site_m2 = {}
    for L in np.unique(locs):
        m = locs == L
        site_m2[L] = max(mse(y[m], pred[m]) - float(sem2[m].mean()), 0.0)
    print("regions %d, model-error variance by moment matching: global %.4f; %s"
          % (len(sids), m2_err,
             ", ".join("%s %.4f" % (k, v) for k, v in sorted(site_m2.items()))))

    y_read, p_read, sd_read = [], [], []
    for s, p, L in zip(sids, pred, locs):
        g = groups[s]
        y_read.extend(g.tolist())
        p_read.extend([p] * len(g))
        sd_read.extend([np.sqrt(g.var(ddof=1) + site_m2[L])] * len(g))
    y_read, p_read, sd_read = map(np.asarray, (y_read, p_read, sd_read))

    within = float(np.mean([groups[s].var(ddof=1) for s in sids]))
    r2b, r2r = r2(y, pred), r2(y_read, p_read)
    print("R2 against region labels             %.4f" % r2b)
    print("R2 against individual readings (%3d) %.4f" % (len(y_read), r2r))
    print("MSE region level %.4f | reading level %.4f | mean within-region variance %.4f"
          % (mse(y, pred), mse(y_read, p_read), within))
    print("=> label averaging raises the apparent R2 by %.4f" % (r2b - r2r))

    z = (y_read - p_read) / sd_read
    cov = {q: float((np.abs(z) <= q).mean()) for q in (1.0, 1.96)}
    ks = stats.kstest(stats.norm.cdf(z), "uniform")
    print("standardised residuals: sd %.3f mean %+.3f | coverage 1sd %.3f (0.683) "
          "1.96sd %.3f (0.950)" % (z.std(ddof=1), z.mean(), cov[1.0], cov[1.96]))
    print("PIT uniformity (KS) D=%.3f p=%.4f" % (ks.statistic, ks.pvalue))

    RESULTS.setdefault("m2", {})[substrate] = {
        "n_regions": len(sids), "n_readings": int(len(y_read)), "m2_err": m2_err, "site_m2": {str(k): float(v) for k, v in site_m2.items()},
        "r2_region": r2b, "r2_reading": r2r, "within_var": within,
        "inflation": r2b - r2r, "z_sd": float(z.std(ddof=1)), "z_mean": float(z.mean()),
        "cov1": cov[1.0], "cov1_96": cov[1.96],
        "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue)}


def m3(groups, clean_only, lab):
    if clean_only:
        groups = {s: g for s, g in groups.items() if abs(lab[s] - g.mean()) < 1e-9}
    print("\n" + "=" * 78)
    print("M3  Measurement design  (%s)"
          % ("189 regions whose label is the reading mean" if clean_only else "all 243"))
    print("=" * 78)
    fit = {"all": icc(list(groups.values()))}
    for L in ("AL", "YD"):
        fit[L] = icc([g for s, g in groups.items() if s.startswith(L)])
    for k, v in fit.items():
        print("%-4s n=%3d  ICC(1,1) %.4f  ICC(1,k) %.4f  within sd %.3f  between sd %.3f"
              % (k, v["n"], v["icc1"], v["icc_k"], np.sqrt(v["msw"]), np.sqrt(v["var_between"])))

    ks = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
    print("\n%6s %10s %10s %10s" % ("k", "all", "Anling", "Yangduo"))
    table = {}
    for k in ks:
        table[k] = {"all": icc_at(fit["all"]["icc1"], k),
                    "AL": icc_at(fit["AL"]["icc1"], k),
                    "YD": icc_at(fit["YD"]["icc1"], k)}
        print("%6d %10.4f %10.4f %10.4f" % (k, table[k]["all"], table[k]["AL"], table[k]["YD"]))

    targets = (0.90, 0.93, 0.95)
    need, marg = {}, {}
    print("\nreadings needed for a target R2 (Spearman-Brown extrapolation):")
    for L in ("all", "AL", "YD"):
        rho = fit[L]["icc1"]
        need[L] = {str(t): (float(np.ceil(t * (1 - rho) / (rho * (1 - t)))) if rho > 0 else None)
                   for t in targets}
        print("  %-4s %s" % (L, "   ".join("%.2f -> %s" % (t, need[L][str(t)])
                                           for t in targets)))
    print("\nmarginal gain of one further reading, from k = 5:")
    for L in ("all", "AL", "YD"):
        rho = fit[L]["icc1"]
        marg[L] = float(icc_at(rho, 6) - icc_at(rho, 5))
        print("  %-4s +%.4f R2  (%.4f -> %.4f)" % (L, marg[L], icc_at(rho, 5), icc_at(rho, 6)))

    RESULTS["m3_clean" if clean_only else "m3"] = {
        "fit": fit, "table": table, "needed": need, "marginal": marg}


if __name__ == "__main__":
    groups, lab, clean = label_policy()
    field_audit()

    sids, y, pred, single = test_ensemble()
    m1("fixed test split, 5-seed ensemble", sids, y, pred, single,
       np.array([clean[s] for s in sids]))

    o_sids, o_y, o_pred = oof_predictions()
    V_OBS = float(o_y.var(ddof=1))
    addr = m1("out-of-fold, all 243 regions", o_sids, o_y, o_pred, None,
              np.array([clean[s] for s in o_sids]))
    m1_ablations(addr)

    m2("out-of-fold, all 243 regions", o_sids, o_y, o_pred, groups)
    cs = [s for s in o_sids if clean[s]]
    idx = [o_sids.index(s) for s in cs]
    m2("out-of-fold, clean-label subset", cs, o_y[idx], o_pred[idx], groups)

    m3(groups, False, lab)
    m3(groups, True, lab)

    out = ROOT / "results" / "limit_analysis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh, indent=1, ensure_ascii=False)
    print("\nwrote %s" % out)
