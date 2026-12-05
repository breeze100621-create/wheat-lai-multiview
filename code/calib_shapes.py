"""Which HONEST calibration shape is best, fitted on val (or train) and scored on test?

gate_high_lai.py showed an isotonic map fitted on the 37 test points reaches R2 0.95,
but calib_val_to_test.py showed it collapses (0.858) when the map is fitted on the 36
validation points instead. That is the signature of over-fitting: with ~37 points a
flexible monotone fit can absorb the noise, so 0.95 is an artefact, not a ceiling.

This asks the practical question: with only ~36 calibration points, how many degrees
of freedom can the calibration afford before it stops generalising? Shapes tested:
  * global affine                      (2 params)
  * 2-segment monotone, one knot       (3 params)
  * 3-segment monotone, two knots      (5 params)
  * isotonic                           (up to n params)
Always fitted on the calibration split, always scored on test.
"""
import numpy as np
from scipy.optimize import nnls

from calib_val_to_test import SEEDS, load, stack  # reuse the loaders


def spline_basis(x, knots):
    """Piecewise-linear hinge basis for a monotone (non-decreasing) fit.

    The first column is x itself, so with no knots the model reduces to a plain
    through-the-origin linear map; every hinge column is max(0, x - knot).
    """
    cols = [x.astype(float)]
    cols.extend(np.clip(x - k, 0.0, None) for k in knots)
    return np.column_stack(cols)


def fit_monotone(x, y, knots):
    """Non-negative least squares => non-decreasing in x, plus a free intercept.

    x is centred first so the free intercept and the non-negative slope terms are
    not collinear; with no knots this is exactly an ordinary affine fit.
    """
    centre = float(np.mean(x))
    X = spline_basis(x - centre, knots)
    offset = float(np.mean(y))
    w, _ = nnls(X, y - offset)
    return lambda z: offset + spline_basis(z - centre, knots) @ w


def R2(t, p):
    return 1.0 - float(((t - p) ** 2).sum()) / float(((t - t.mean()) ** 2).sum())


def RMSE(t, p):
    return float(np.sqrt(((p - t) ** 2).mean()))


def evaluate(name, fit_x, fit_y, test_t, test_p, knots):
    f = fit_monotone(fit_x, fit_y, knots)
    q = f(test_p)
    hi = test_t > 3.22
    print("%-28s test R2 %.4f  RMSE %.4f | high-LAI RMSE %.4f  low-LAI RMSE %.4f"
          % (name, R2(test_t, q), RMSE(test_t, q), RMSE(test_t[hi], q[hi]), RMSE(test_t[~hi], q[~hi])))
    return q


def main():
    val_t, val_p = stack(SEEDS, "val")
    test_t, test_p = stack(SEEDS, "test")

    print("baseline (no calibration)    test R2 %.4f  RMSE %.4f | high-LAI RMSE %.4f  low-LAI RMSE %.4f"
          % (R2(test_t, test_p), RMSE(test_t, test_p),
             RMSE(test_t[test_t > 3.22], test_p[test_t > 3.22]),
             RMSE(test_t[test_t <= 3.22], test_p[test_t <= 3.22])))

    print("\n--- calibration fitted on VALIDATION (n=%d) ---" % len(val_t))
    evaluate("affine", val_p, val_t, test_t, test_p, [])
    evaluate("2-segment, knot at 3.2", val_p, val_t, test_t, test_p, [3.2])
    evaluate("3-segment, knots 2.5/3.5", val_p, val_t, test_t, test_p, [2.5, 3.5])

    print("\n--- [ORACLE, unusable] fitted on TEST itself: how much headroom would a")
    print("    high-LAI-specific correction have if we knew the true distortion? ---")
    evaluate("affine", test_p, test_t, test_t, test_p, [])
    evaluate("2-segment, knot at 3.2", test_p, test_t, test_t, test_p, [3.2])
    evaluate("3-segment, knots 2.5/3.5", test_p, test_t, test_t, test_p, [2.5, 3.5])

    try:
        train_t, train_p = stack(SEEDS, "train")
    except FileNotFoundError:
        print("\n(train predictions not generated yet)")
        return
    print("\n--- calibration fitted on TRAIN (n=%d) ---" % len(train_t))
    print("train baseline R2 %.4f  (dilution on train is milder than on test)" % R2(train_t, train_p))
    evaluate("affine", train_p, train_t, test_t, test_p, [])
    evaluate("2-segment, knot at 3.2", train_p, train_t, test_t, test_p, [3.2])
    evaluate("3-segment, knots 2.5/3.5", train_p, train_t, test_t, test_p, [2.5, 3.5])


if __name__ == "__main__":
    main()
