"""Generic paired comparison of a pooling / normalisation arm against the baseline.

Covers both evaluation regimes in one place:
  * in-distribution arms (basic split, both sites in the test set) -> AL/YD reported
    separately because Yangduo is the bottleneck;
  * cross-site arms (single site in the test set) -> only the overall score exists.

Usage:  python analyze_arm.py mil
        python analyze_arm.py gn
        python analyze_arm.py gn_cross
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RUNS = Path(r"E:\wheat_LAI\wheat_LAI_v2\runs")
SEEDS = (42, 43, 44)

BASELINE = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44"}
CROSS_BASE = {sd: "cross_yd2al_s%d" % sd for sd in SEEDS}

ARMS = {
    "mil": {"base": BASELINE,
            "runs": {sd: "basic_b2_mil_s%d" % sd for sd in SEEDS}},
    "gn": {"base": BASELINE,
           "runs": {sd: "basic_b2_gn_s%d" % sd for sd in SEEDS}},
    "gn_cross": {"base": CROSS_BASE,
                 "runs": {sd: "cross_yd2al_gn_s%d" % sd for sd in SEEDS}},
    "freq": {"base": BASELINE, "runs": {sd: "basic_b2_freq_s%d" % sd for sd in SEEDS}},
    "bilin": {"base": BASELINE, "runs": {sd: "basic_b2_bilin_s%d" % sd for sd in SEEDS}},
    "fpn": {"base": BASELINE, "runs": {sd: "basic_b2_fpn_s%d" % sd for sd in SEEDS}},
    "deform": {"base": BASELINE, "runs": {sd: "basic_b2_deform_s%d" % sd for sd in SEEDS}},
    "ema": {"base": BASELINE, "ckpt": "ema",
            "runs": {sd: "basic_b2_ema_s%d" % sd for sd in SEEDS},
            "base_ckpt": "last"},
    "ssl": {"base": BASELINE, "runs": {sd: "basic_b2_ssl_s%d" % sd for sd in SEEDS}},
}


def read(run, ckpt="last"):
    path = RUNS / run / ("%s_test_predictions.csv" % ckpt)
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return [(r["location"], float(r["LAI"]), float(r["pred"])) for r in csv.DictReader(fh)]


def R2(y, p):
    return 1.0 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def score(run, ckpt="last"):
    rows = read(run, ckpt)
    loc = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    p = np.array([r[2] for r in rows])
    out = {"all": R2(y, p), "rmse": float(np.sqrt(((p - y) ** 2).mean())),
           "bias": float((p - y).mean()),
           "slope": float(np.polyfit(y, p, 1)[0])}
    for L in ("AL", "YD"):
        m = loc == L
        if m.sum() > 2:
            out[L] = R2(y[m], p[m])
            out[L + "_rmse"] = float(np.sqrt(((p[m] - y[m]) ** 2).mean()))
    return out


def paired(vals, label):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2 or np.allclose(v, v[0]):
        print("  %-22s mean %+.4f  positive %d/%d (degenerate)" % (label, v.mean(), int((v > 0).sum()), len(v)))
        return
    t, p = stats.ttest_1samp(v, 0.0)
    print("  %-22s mean %+.4f  sd %.4f  positive %d/%d  t=%+.2f  p=%.4f"
          % (label, v.mean(), v.std(ddof=1), int((v > 0).sum()), len(v), t, p))


def main():
    arm = sys.argv[1] if len(sys.argv) > 1 else "mil"
    spec = ARMS[arm]
    ckpt = spec.get("ckpt", "last")
    base_ckpt = spec.get("base_ckpt", ckpt)
    base = {sd: score(spec["base"][sd], base_ckpt) for sd in SEEDS}
    try:
        cand = {sd: score(spec["runs"][sd], ckpt) for sd in SEEDS}
    except FileNotFoundError as exc:
        print("missing run: %s" % exc)
        for sd in SEEDS:
            path = RUNS / spec["runs"][sd] / ("%s_test_predictions.csv" % ckpt)
            print("  %s exists=%s" % (spec["runs"][sd], path.exists()))
        return

    print("=== %s vs baseline (3 seeds, last checkpoint) ===" % arm)
    for name, d in (("baseline", base), ("arm", cand)):
        line = []
        for k in ("all", "rmse", "AL", "YD"):
            v = [d[sd][k] for sd in SEEDS if k in d[sd]]
            if v:
                line.append("%s=%.4f" % (k, np.mean(v)))
        print("  %-9s %s" % (name, "  ".join(line)))

    print("  per seed (all / AL / YD):")
    for sd in SEEDS:
        c = cand[sd]
        b = base[sd]
        print("    s%-3d arm %.4f / %s / %s   base %.4f / %s / %s"
              % (sd, c["all"],
                 ("%.4f" % c["AL"]) if "AL" in c else " - ",
                 ("%.4f" % c["YD"]) if "YD" in c else " - ",
                 b["all"],
                 ("%.4f" % b["AL"]) if "AL" in b else " - ",
                 ("%.4f" % b["YD"]) if "YD" in b else " - "))

    print("  paired deltas:")
    paired([cand[sd]["all"] - base[sd]["all"] for sd in SEEDS], "overall R2")
    paired([cand[sd]["rmse"] - base[sd]["rmse"] for sd in SEEDS], "RMSE (lower better)")
    if all("AL" in cand[sd] for sd in SEEDS):
        paired([cand[sd]["AL"] - base[sd]["AL"] for sd in SEEDS], "Anling R2")
        paired([cand[sd]["YD"] - base[sd]["YD"] for sd in SEEDS], "Yangduo R2")
    print("  mean bias  arm %+.3f  baseline %+.3f"
          % (np.mean([cand[sd]["bias"] for sd in SEEDS]), np.mean([base[sd]["bias"] for sd in SEEDS])))


if __name__ == "__main__":
    main()
