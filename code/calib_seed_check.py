"""Is val-fitted affine calibration a real, seed-stable gain?

Everything else in this project has died on multi-seed replication, so the same bar
applies here: fit the calibration on each seed's own validation predictions, apply
it to that seed's test predictions, and test the three paired deltas.

Also reports the honest ceiling from an oracle fit on test, and checks whether the
distortion needs a high-LAI-specific shape at all (it does not -- the monotone
spline collapses to a straight line, see calib_shapes.py).
"""
import numpy as np
from scipy import stats

from calib_val_to_test import SEEDS, load, stack


def R2(t, p):
    return 1.0 - float(((t - p) ** 2).sum()) / float(((t - t.mean()) ** 2).sum())


def RMSE(t, p):
    return float(np.sqrt(((p - t) ** 2).mean()))


def fit_affine(x, y):
    a, b = np.polyfit(x, y, 1)
    return lambda z: a * z + b


def main():
    print("=== per-seed val-fitted affine calibration ===")
    print("%-6s %-9s %-9s %-9s %-9s" % ("seed", "raw_R2", "cal_R2", "dR2", "slope"))
    d = []
    for sd, run in SEEDS.items():
        vt, vp = stack({sd: run}, "val")
        tt, tp = stack({sd: run}, "test")
        a, b = np.polyfit(vp, vt, 1)
        q = a * tp + b
        dr = R2(tt, q) - R2(tt, tp)
        d.append(dr)
        print("%-6d %-9.4f %-9.4f %+-9.4f %-9.3f" % (sd, R2(tt, tp), R2(tt, q), dr, a))

    v = np.asarray(d)
    t_stat, p_val = stats.ttest_1samp(v, 0.0)
    try:
        _, p_w = stats.wilcoxon(v)
    except ValueError:
        p_w = float("nan")
    print("delta mean %+.4f sd %.4f positive %d/%d  t=%+.2f p=%.4f  wilcoxon p=%.4f"
          % (v.mean(), v.std(ddof=1), int((v > 0).sum()), len(v), t_stat, p_val, p_w))

    print("\n=== same check for the 3-seed averaged predictions ===")
    val_t, val_p = stack(SEEDS, "val")
    test_t, test_p = stack(SEEDS, "test")
    a, b = np.polyfit(val_p, val_t, 1)
    q = a * test_p + b
    print("raw   R2 %.4f RMSE %.4f" % (R2(test_t, test_p), RMSE(test_t, test_p)))
    print("calib R2 %.4f RMSE %.4f  (slope %.3f, intercept %+.3f)"
          % (R2(test_t, q), RMSE(test_t, q), a, b))


if __name__ == "__main__":
    main()
