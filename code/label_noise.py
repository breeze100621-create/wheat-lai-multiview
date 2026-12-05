"""Label reliability of the SunScan target, and the R2 it caps.

Data source
-----------
`E:\\wheat_LAI\\raw_LAI\\LAI_all_valid_measurements.xlsx` (sheet All_Valid_LAI) keeps
every individual SunScan reading: 1214 readings over 243 regions, 242 regions with 5
readings and one (AL_AD5_R27) with 4. The model's label is the per-region mean, with
manual corrections applied to 54 regions (see outputs/lai_label_reliability in the
original project).

Why it matters
--------------
The label is itself a measurement. Its reliability is the intraclass correlation of
the region mean:

    ICC(1,1) = (MSB - MSW) / (MSB + (n-1) MSW)      single reading
    ICC(1,k) = (MSB - MSW) / MSB                    mean of k readings

ICC(1,k) is the fraction of label variance that is real signal, so no predictor of the
underlying LAI can exceed R2 = ICC(1,k) against these labels. This ceiling does not
depend on model design or on how many regions you photograph - it is set by how many
times LAI was measured per region.

Also projects how many readings per region would be needed to lift the ceiling.
"""
import numpy as np
import pandas as pd
from pathlib import Path

# The deposited copy of the readings; the original workbook lives outside this
# project and falls back to it only if the CSV has not been generated.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_READINGS_CSV = PROJECT_ROOT / "data" / "labels" / "readings.csv"
RAW = str(_READINGS_CSV) if _READINGS_CSV.exists() else r"E:\wheat_LAI\raw_LAI\LAI_all_valid_measurements.xlsx"

# measured on the basic split, fixed last checkpoint, 5 seeds 42-46
MEASURED = {
    "single model, 5-seed mean": 0.8985,
    "5-seed ensemble (raw)": 0.9038,
    "5-seed ensemble + val calibration": 0.9134,
}


def icc(groups):
    """One-way random-effects ICC(1,1) and ICC(1,k) plus variance components."""
    n_i = np.array([len(g) for g in groups], dtype=float)
    means = np.array([g.mean() for g in groups])
    k = len(groups)
    grand = means.mean()
    ss_between = float((n_i * (means - grand) ** 2).sum())
    ss_within = float(sum(((g - g.mean()) ** 2).sum() for g in groups))
    df_b, df_w = k - 1, int((n_i - 1).sum())
    msb, msw = ss_between / df_b, ss_within / df_w
    n0 = (n_i.sum() - (n_i ** 2).sum() / n_i.sum()) / (k - 1)   # effective n
    icc1 = (msb - msw) / (msb + (n0 - 1) * msw)
    icck = (msb - msw) / msb
    return {"n_regions": k, "mean_readings": n_i.mean(), "icc_single": icc1,
            "icc_mean": icck, "sigma_w2": msw, "sigma_b2": max((msb - msw) / n0, 1e-12),
            "n0": n0}


def icc_k(rho1, k):
    """Spearman-Brown projection: reliability of a k-reading mean."""
    return k * rho1 / (1.0 + (k - 1.0) * rho1)


def _n_for(rho1, target):
    """Readings per region needed for the mean to reach reliability `target`."""
    if target >= 1.0 or rho1 <= 0:
        return "inf"
    return "%.0f" % np.ceil((target * (1 - rho1)) / (rho1 * (1 - target)))


def report(groups, tag):
    s = icc(groups)
    ceiling = s["icc_mean"]
    print("\n--- %s ---" % tag)
    print("  regions %d, readings/region %.2f (effective %.2f)"
          % (s["n_regions"], s["mean_readings"], s["n0"]))
    print("  within-region SD of ONE reading   : %.4f LAI" % np.sqrt(s["sigma_w2"]))
    print("  between-region SD (true signal)   : %.4f LAI" % np.sqrt(s["sigma_b2"]))
    print("  ICC(1,1)  single reading          : %.4f" % s["icc_single"])
    print("  ICC(1,%.0f) mean of %.0f readings     : %.4f"
          % (s["mean_readings"], s["mean_readings"], ceiling))
    print("  => R2 ceiling from label noise    : %.4f" % ceiling)
    print("  readings/region needed for ceiling 0.93 / 0.95 : %s / %s"
          % (_n_for(s["icc_single"], 0.93), _n_for(s["icc_single"], 0.95)))
    # The manuscript prices one further reading against one further model
    # (Section 5.3), so print ICC(1, k) at the sample mean k and at k + 1.
    k = int(round(s["mean_readings"]))
    now, nxt = float(icc_k(s["icc_single"], k)), float(icc_k(s["icc_single"], k + 1))
    print("  ICC(1,%d) %.4f -> ICC(1,%d) %.4f  : one further reading worth %+.4f"
          % (k, now, k + 1, nxt, nxt - now))
    return ceiling


def main():
    raw = pd.read_csv(RAW) if RAW.endswith(".csv") else pd.read_excel(RAW, sheet_name="All_Valid_LAI")
    groups = [g["LAI"].to_numpy(float) for _, g in raw.groupby("sample_id")]
    all_ceiling = report(groups, "all 243 regions")

    for loc, sub in raw.groupby("location"):
        report([g["LAI"].to_numpy(float) for _, g in sub.groupby("sample_id")],
               "location %s" % loc)

    print("\n" + "=" * 78)
    print("Measured against the ceiling")
    print("=" * 78)
    for name, value in MEASURED.items():
        print("  %-36s R2 %.4f   (%+.4f vs ceiling %.4f)"
              % (name, value, value - all_ceiling, all_ceiling))
    print("\n  A raw R2 sitting on the ceiling means the residual error is the SunScan")
    print("  repeat-measurement noise itself, not model error. A value slightly above it")
    print("  is within the estimation uncertainty of an ICC fitted on 243 regions, or")
    print("  reflects a favourable 37-region test draw - not capability the labels support.")


if __name__ == "__main__":
    main()
