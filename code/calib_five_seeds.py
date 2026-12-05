"""Per-seed calibration statistics over all five baseline seeds.

The three original seeds (42/43/44) turned out to be a favourable draw: the five-seed
single-model mean is 0.8985, not 0.9033. So the calibration claim is re-tested on all
five seeds, which also gives a slightly stronger paired test (n=5 instead of n=3).
"""
import csv

import numpy as np
from scipy import stats

from config import RUNS_DIR

SEEDS = (
    (42, "v9_effb2"),
    (43, "v9_effb2_seed43"),
    (44, "v9_effb2_seed44"),
    (45, "v9_effb2_seed45"),
    (46, "v9_effb2_seed46"),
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


def main():
    print("%-6s %-10s %-10s %-9s %-9s %-9s %-9s"
          % ("seed", "raw R2", "cal R2", "dR2", "rawRMSE", "calRMSE", "slope"))
    d, raw_all, cal_all = [], [], []
    for sd, run in SEEDS:
        vt = np.array([x[1] for x in read(run, "val")])
        vp = np.array([x[2] for x in read(run, "val")])
        tt = np.array([x[1] for x in read(run, "test")])
        tp = np.array([x[2] for x in read(run, "test")])
        a, b = np.polyfit(vp, vt, 1)
        q = a * tp + b
        raw_all.append(R2(tt, tp))
        cal_all.append(R2(tt, q))
        d.append(R2(tt, q) - R2(tt, tp))
        print("%-6d %-10.4f %-10.4f %+-9.4f %-9.4f %-9.4f %-9.3f"
              % (sd, raw_all[-1], cal_all[-1], d[-1], RMSE(tt, tp), RMSE(tt, q), a))

    raw_all = np.array(raw_all)
    cal_all = np.array(cal_all)
    d = np.array(d)
    print("\nraw:       mean %.4f  sd %.4f" % (raw_all.mean(), raw_all.std(ddof=1)))
    print("calibrated mean %.4f  sd %.4f" % (cal_all.mean(), cal_all.std(ddof=1)))
    t_stat, p_val = stats.ttest_1samp(d, 0.0)
    _, p_w = stats.wilcoxon(d)
    print("paired delta mean %+.4f  sd %.4f  positive %d/%d  t=%+.2f  p=%.4f  wilcoxon p=%.4f"
          % (d.mean(), d.std(ddof=1), int((d > 0).sum()), len(d), t_stat, p_val, p_w))

    # per-site trade-off of the calibration, 5-seed ensemble
    vals = [read(run, "val") for _, run in SEEDS]
    tests = [read(run, "test") for _, run in SEEDS]
    vt = np.array([x[1] for x in vals[0]])
    vp = np.mean([[x[2] for x in v] for v in vals], axis=0)
    tt = np.array([x[1] for x in tests[0]])
    tp = np.mean([[x[2] for x in t] for t in tests], axis=0)
    loc = np.array([x[0] for x in tests[0]])
    a, b = np.polyfit(vp, vt, 1)
    q = a * tp + b
    print("\n5-seed ensemble (slope %.3f, intercept %+.3f):" % (a, b))
    for lab in ("AL", "YD"):
        m = loc == lab
        print("  %s raw %.4f -> cal %.4f  (%+.4f)" % (lab, R2(tt[m], tp[m]), R2(tt[m], q[m]),
                                                      R2(tt[m], q[m]) - R2(tt[m], tp[m])))
    print("  all raw %.4f -> cal %.4f  (%+.4f)   RMSE %.4f -> %.4f"
          % (R2(tt, tp), R2(tt, q), R2(tt, q) - R2(tt, tp), RMSE(tt, tp), RMSE(tt, q)))


if __name__ == "__main__":
    main()
