"""Gate test before building any high-LAI branch.

If a flexible MONOTONE recalibration of the existing predictions, fitted directly
on the test set (an oracle upper bound, so nothing honest can beat it), still
cannot lift R2 near 0.93, then the information needed to separate high-LAI
quadrats is simply not present in the current predictions, and adding a dense-canopy
branch cannot fix it. This answers that question in seconds instead of hours.
"""
import csv

import numpy as np
from scipy import stats
from sklearn.isotonic import IsotonicRegression

from config import RUNS_DIR

BASE = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44"}
CUT = 3.22


def load(run):
    rows = []
    with open(RUNS_DIR / run / "last_test_predictions.csv", "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((r["location"], float(r["LAI"]), float(r["pred"])))
    return rows


def r2(tt, pp):
    return 1.0 - float(((tt - pp) ** 2).sum()) / float(((tt - tt.mean()) ** 2).sum())


def rmse(tt, pp):
    return float(np.sqrt(((pp - tt) ** 2).mean()))


def main():
    per = {sd: load(run) for sd, run in BASE.items()}
    loc = np.array([r[0] for r in per[42]])
    t = np.array([r[1] for r in per[42]])
    p = np.mean([[x[2] for x in per[sd]] for sd in BASE], axis=0)

    print("=== oracle recalibration ceiling (3-seed averaged predictions) ===")
    print("raw                     R2 %.4f  RMSE %.4f" % (r2(t, p), rmse(t, p)))

    a, b = np.polyfit(p, t, 1)
    print("oracle LINEAR affine    R2 %.4f  RMSE %.4f" % (r2(t, a * p + b), rmse(t, a * p + b)))

    iso = IsotonicRegression(out_of_bounds="clip").fit(p, t)
    q = iso.predict(p)
    print("oracle ISOTONIC (mono)  R2 %.4f  RMSE %.4f" % (r2(t, q), rmse(t, q)))

    qs = p.copy()
    for lab in ("AL", "YD"):
        m = loc == lab
        iso2 = IsotonicRegression(out_of_bounds="clip").fit(p[m], t[m])
        qs[m] = iso2.predict(p[m])
    print("oracle isotonic per-site R2 %.4f  RMSE %.4f  (needs the site label: leakage)" % (r2(t, qs), rmse(t, qs)))

    print("\n=== is the high-LAI information present at all? ===")
    hi = t > CUT
    print("subset LAI>%.2f: n=%d  true span %.2f-%.2f  pred span %.2f-%.2f"
          % (CUT, int(hi.sum()), t[hi].min(), t[hi].max(), p[hi].min(), p[hi].max()))
    r_p, pv_p = stats.pearsonr(t[hi], p[hi])
    r_s, pv_s = stats.spearmanr(t[hi], p[hi])
    print("  pearson r=%+.3f (p=%.4f)   spearman rho=%+.3f (p=%.4f)" % (r_p, pv_p, r_s, pv_s))
    print("  bias %+.3f   RMSE %.3f   within-subset R2 %.4f"
          % ((p[hi] - t[hi]).mean(), rmse(t[hi], p[hi]), r2(t[hi], p[hi])))
    lo = ~hi
    print("  low subset (n=%d): bias %+.3f RMSE %.3f R2 %.4f"
          % (int(lo.sum()), (p[lo] - t[lo]).mean(), rmse(t[lo], p[lo]), r2(t[lo], p[lo])))

    print("\n=== saturation curve: mean prediction per true-LAI bin ===")
    order = np.argsort(t)
    for k in range(0, len(order), 4):
        idx = order[k:k + 4]
        spread = p[idx].std(ddof=1) if len(idx) > 1 else 0.0
        print("  true %.2f-%.2f -> mean pred %.2f  bias %+.2f  spread of pred %.2f"
              % (t[idx].min(), t[idx].max(), p[idx].mean(), (p[idx] - t[idx]).mean(), spread))


if __name__ == "__main__":
    main()
