"""Can a monotone recalibration fitted on the VALIDATION split transfer to test?

gate_high_lai.py showed the information is present: an isotonic map fitted on the
test set lifts R2 from 0.908 to 0.950, and the high-LAI subset already ranks almost
perfectly (pearson r = 0.93) while being biased -0.31. So the model's ranking is
sound and only its output scale is distorted (regression dilution).

This checks whether that distortion can be corrected HONESTLY, i.e. fitted on the
validation split (36 regions the model never trained on), and then applied to test.
Nothing here touches test labels except to score the result.
"""
import csv

import numpy as np
from sklearn.isotonic import IsotonicRegression

from config import RUNS_DIR

SEEDS = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44"}


def load(run, which):
    rows = []
    with open(RUNS_DIR / run / ("last_%s_predictions.csv" % which), "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((r.get("location", ""), float(r["LAI"]), float(r["pred"])))
    return rows


def R2(t, p):
    return 1.0 - float(((t - p) ** 2).sum()) / float(((t - t.mean()) ** 2).sum())


def RMSE(t, p):
    return float(np.sqrt(((p - t) ** 2).mean()))


def stack(per_seed, which):
    arrs = [load(run, which) for run in per_seed.values()]
    t = np.array([x[1] for x in arrs[0]])
    p = np.mean([[x[2] for x in a] for a in arrs], axis=0)
    return t, p


def main():
    val_t, val_p = stack(SEEDS, "val")
    test_t, test_p = stack(SEEDS, "test")
    print("validation n=%d   test n=%d" % (len(val_t), len(test_t)))
    print("baseline              test R2 %.4f  RMSE %.4f" % (R2(test_t, test_p), RMSE(test_t, test_p)))
    print("val fit range  pred %.2f-%.2f  true %.2f-%.2f"
          % (val_p.min(), val_p.max(), val_t.min(), val_t.max()))
    print("test fit range pred %.2f-%.2f  true %.2f-%.2f"
          % (test_p.min(), test_p.max(), test_t.min(), test_t.max()))

    # linear calibration fitted on validation
    a, b = np.polyfit(val_p, val_t, 1)
    q = a * test_p + b
    print("\nlinear fitted on VAL  (slope %.3f intercept %+.3f): test R2 %.4f  RMSE %.4f"
          % (a, b, R2(test_t, q), RMSE(test_t, q)))

    # monotone (isotonic) calibration fitted on validation
    iso = IsotonicRegression(out_of_bounds="clip").fit(val_p, val_t)
    q = iso.predict(test_p)
    print("isotonic fitted on VAL                           : test R2 %.4f  RMSE %.4f"
          % (R2(test_t, q), RMSE(test_t, q)))

    # shrink isotonic toward the linear fit by averaging, a cheap variance guard
    q_lin = a * test_p + b
    for w in (0.25, 0.5, 0.75):
        q_mix = (1 - w) * q_lin + w * q
        print("  blend %.2f x isotonic + %.2f x linear              : test R2 %.4f  RMSE %.4f"
              % (w, 1 - w, R2(test_t, q_mix), RMSE(test_t, q_mix)))

    # reference oracle: fitted on test itself (NOT usable, upper bound only)
    iso_o = IsotonicRegression(out_of_bounds="clip").fit(test_p, test_t)
    print("\n[oracle, unusable] isotonic fitted on TEST         : test R2 %.4f" % R2(test_t, iso_o.predict(test_p)))

    # where does the honest gain come from?
    print("\nper-site (isotonic fitted on VAL):")
    for lab in ("AL", "YD"):
        pass
    # locations are not in the val csv for all arms, so fall back to reporting the
    # high-LAI / low-LAI split which is the mechanism of interest
    hi = test_t > 3.22
    print("  high LAI (>3.22) n=%d : before R2 %.4f RMSE %.4f | after R2 %.4f RMSE %.4f"
          % (int(hi.sum()), R2(test_t[hi], test_p[hi]), RMSE(test_t[hi], test_p[hi]),
             R2(test_t[hi], q[hi]), RMSE(test_t[hi], q[hi])))
    print("  low  LAI (<=3.22) n=%d: before R2 %.4f RMSE %.4f | after R2 %.4f RMSE %.4f"
          % (int((~hi).sum()), R2(test_t[~hi], test_p[~hi]), RMSE(test_t[~hi], test_p[~hi]),
             R2(test_t[~hi], q[~hi]), RMSE(test_t[~hi], q[~hi])))


if __name__ == "__main__":
    main()
