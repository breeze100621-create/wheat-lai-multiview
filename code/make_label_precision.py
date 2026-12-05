"""Per-region label precision, derived from the repeated SunScan readings.

Source: `E:\\wheat_LAI\\raw_LAI\\LAI_all_valid_measurements.xlsx` (sheet All_Valid_LAI),
1214 individual readings over 243 regions (5 readings each, one region has 4).

For each region this writes the number of readings, the mean (what the model is
trained on), the within-region SD, and the standard error of that mean

    SEM_i = sd_i / sqrt(n_i)

SEM_i is the precision of the label. Two downstream uses:
  * inverse-variance sample weighting (weights proportional to 1/SEM^2), because
    weighted least squares is the correct estimator when observations have unequal
    error variance;
  * supervision of a predictive-uncertainty head, since a calibrated model should
    report a sigma that tracks this measured spread.
"""
import numpy as np
import pandas as pd

from config import DATA_DIR

RAW = r"E:\wheat_LAI\raw_LAI\LAI_all_valid_measurements.xlsx"
OUT = DATA_DIR / "features" / "region_label_precision.csv"

# guard rails: raw 1/SEM^2 spans a factor of ~340, which would let a handful of
# very precise regions dominate the loss
WEIGHT_MIN = 0.25
WEIGHT_MAX = 4.0


def main():
    raw = pd.read_excel(RAW, sheet_name="All_Valid_LAI")
    grp = raw.groupby("sample_id")["LAI"]
    frame = pd.DataFrame({
        "n_readings": grp.size(),
        "reading_mean": grp.mean(),
        "reading_sd": grp.std(ddof=1),
        "location": raw.groupby("sample_id")["location"].first(),
    })
    frame["label_sem"] = frame["reading_sd"] / np.sqrt(frame["n_readings"])

    inv = 1.0 / frame["label_sem"].pow(2)
    inv = inv / inv.mean()
    frame["weight_invvar_raw"] = inv
    frame["weight_invvar"] = inv.clip(WEIGHT_MIN, WEIGHT_MAX)
    frame["weight_invvar"] = frame["weight_invvar"] / frame["weight_invvar"].mean()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.reset_index().to_csv(OUT, index=False, encoding="utf-8-sig")

    print("wrote %s  (%d regions)" % (OUT, len(frame)))
    print("\nlabel SEM: mean %.3f  median %.3f  min %.3f  max %.3f"
          % (frame["label_sem"].mean(), frame["label_sem"].median(),
             frame["label_sem"].min(), frame["label_sem"].max()))
    print("within-region SD: mean %.3f  median %.3f"
          % (frame["reading_sd"].mean(), frame["reading_sd"].median()))
    print("\nraw inverse-variance weights span %.1f .. %.1f (ratio %.0fx);"
          % (frame["weight_invvar_raw"].min(), frame["weight_invvar_raw"].max(),
             frame["weight_invvar_raw"].max() / frame["weight_invvar_raw"].min()))
    print("after clipping to [%.2f, %.2f] and renormalising: %.2f .. %.2f"
          % (WEIGHT_MIN, WEIGHT_MAX, frame["weight_invvar"].min(), frame["weight_invvar"].max()))
    for loc, sub in frame.groupby("location"):
        print("  %s: %d regions, mean SEM %.3f, mean weight %.3f"
              % (loc, len(sub), sub["label_sem"].mean(), sub["weight_invvar"].mean()))


if __name__ == "__main__":
    main()
