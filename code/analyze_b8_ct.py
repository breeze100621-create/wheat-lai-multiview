"""Fair verdict on the CNN+Transformer branch: batch 8, 3 seeds, last checkpoint.

The earlier batch-4 verdict was not trustworthy (batch-4 seed sd = 0.031, versus 0.006
at batch 8, so a ~0.02 effect was inside the noise). This compares the batch-8 CT runs
against the batch-8 avg-pool baseline, which differ only in `ct_enabled`.

Reports both the raw test R2 and the validation-calibrated R2, because the final
reported pipeline includes the calibration.
"""
import csv

import numpy as np
from scipy import stats

from config import RUNS_DIR

SEEDS = (42, 43, 44)
BASE = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44"}
CT = {sd: "b8_ct_s%d" % sd for sd in SEEDS}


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


def score(run):
    vt = np.array([x[1] for x in read(run, "val")])
    vp = np.array([x[2] for x in read(run, "val")])
    tt = np.array([x[1] for x in read(run, "test")])
    tp = np.array([x[2] for x in read(run, "test")])
    loc = np.array([x[0] for x in read(run, "test")])
    a, b = np.polyfit(vp, vt, 1)
    q = a * tp + b
    al = loc == "AL"
    yd = loc == "YD"
    return {
        "raw": R2(tt, tp), "cal": R2(tt, q), "rmse": RMSE(tt, tp), "cal_rmse": RMSE(tt, q),
        "al": R2(tt[al], tp[al]), "yd": R2(tt[yd], tp[yd]),
        "cal_al": R2(tt[al], q[al]), "cal_yd": R2(tt[yd], q[yd]),
    }


def paired(vals, label):
    v = np.asarray(vals, dtype=float)
    if len(v) < 2 or np.allclose(v, v[0]):
        print("%-26s mean %+.4f positive %d/%d (degenerate)" % (label, v.mean(), int((v > 0).sum()), len(v)))
        return
    t_stat, p_val = stats.ttest_1samp(v, 0.0)
    print("%-26s mean %+.4f  sd %.4f  positive %d/%d  t=%+.2f  p=%.4f"
          % (label, v.mean(), v.std(ddof=1), int((v > 0).sum()), len(v), t_stat, p_val))


def main():
    base = {sd: score(BASE[sd]) for sd in SEEDS}
    try:
        ct = {sd: score(CT[sd]) for sd in SEEDS}
    except FileNotFoundError as exc:
        print("missing run: %s" % exc)
        return

    print("=== 3-seed mean +- sd, batch 8, last checkpoint ===")
    keys = ("raw", "cal", "rmse", "cal_rmse", "al", "yd", "cal_al", "cal_yd")
    print("%-14s %s" % ("arm", " ".join("%-9s" % k for k in keys)))
    for tag, d in (("baseline", base), ("CNN+Transf", ct)):
        vals = [np.mean([d[sd][k] for sd in SEEDS]) for k in keys]
        sds = [np.std([d[sd][k] for sd in SEEDS], ddof=1) for k in keys]
        print("%-14s %s" % (tag, " ".join("%.4f+-%.3f" % (v, s) for v, s in zip(vals, sds))))

    print("\n=== paired deltas: CT - baseline ===")
    print("%-6s %-9s %-9s %-9s %-9s %-9s" % ("seed", "d_raw", "d_cal", "d_AL", "d_YD", "d_calYD"))
    for key in ("raw", "cal", "al", "yd", "cal_yd"):
        pass
    for sd in SEEDS:
        print("%-6d %+-9.4f %+-9.4f %+-9.4f %+-9.4f %+-9.4f"
              % (sd, ct[sd]["raw"] - base[sd]["raw"], ct[sd]["cal"] - base[sd]["cal"],
                 ct[sd]["al"] - base[sd]["al"], ct[sd]["yd"] - base[sd]["yd"],
                 ct[sd]["cal_yd"] - base[sd]["cal_yd"]))
    print()
    paired([ct[sd]["raw"] - base[sd]["raw"] for sd in SEEDS], "overall R2 (raw)")
    paired([ct[sd]["cal"] - base[sd]["cal"] for sd in SEEDS], "overall R2 (calibrated)")
    paired([ct[sd]["al"] - base[sd]["al"] for sd in SEEDS], "Anling R2 (raw)")
    paired([ct[sd]["yd"] - base[sd]["yd"] for sd in SEEDS], "Yangduo R2 (raw)")
    paired([ct[sd]["cal_yd"] - base[sd]["cal_yd"] for sd in SEEDS], "Yangduo R2 (calibrated)")


if __name__ == "__main__":
    main()
