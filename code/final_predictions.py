"""Produce the single final prediction table to be reported / used.

Definition of the reported pipeline (basic split, fixed last checkpoint):
  1. raw prediction  = mean of the 5 seed models' test predictions
  2. final prediction = 1.138 * raw - 0.251, where the two coefficients were fitted
     on the 36 validation regions (truth ~ prediction) and never touch test labels

Outputs results/final_test_predictions.csv with per-region numbers, plus the summary
metrics for both the raw and the calibrated column.
"""
import csv

import numpy as np

from config import PROJECT_ROOT, RUNS_DIR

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
            rows.append({"id": r["sample_id"], "loc": r["location"],
                         "y": float(r["LAI"]), "p": float(r["pred"])})
    return rows


def R2(t, p):
    return 1.0 - float(((t - p) ** 2).sum()) / float(((t - t.mean()) ** 2).sum())


def RMSE(t, p):
    return float(np.sqrt(((p - t) ** 2).mean()))


def MAE(t, p):
    return float(np.abs(p - t).mean())


def main():
    val = [read(run, "val") for _, run in SEEDS]
    test = [read(run, "test") for _, run in SEEDS]

    v_y = np.array([r["y"] for r in val[0]])
    v_p = np.mean([[r["p"] for r in v] for v in val], axis=0)
    a, b = np.polyfit(v_p, v_y, 1)
    print("calibration fitted on %d validation regions:  y_final = %.4f * y_raw %+.4f"
          % (len(v_y), a, b))
    print("(validation prediction range %.2f-%.2f, true range %.2f-%.2f)"
          % (v_p.min(), v_p.max(), v_y.min(), v_y.max()))

    y = np.array([r["y"] for r in test[0]])
    raw = np.mean([[r["p"] for r in t] for t in test], axis=0)
    cal = a * raw + b
    loc = np.array([r["loc"] for r in test[0]])
    ids = [r["id"] for r in test[0]]

    print("\n%-28s %-9s %-9s %-9s" % ("", "R2", "RMSE", "MAE"))
    for tag, pred in (("raw (5-seed average)", raw), ("final (calibrated)", cal)):
        print("%-28s %-9.4f %-9.4f %-9.4f" % (tag, R2(y, pred), RMSE(y, pred), MAE(y, pred)))
    for lab, name in (("AL", "Anling"), ("YD", "Yangduo")):
        m = loc == lab
        print("  %-26s %-9.4f %-9.4f %-9.4f"
              % (name, R2(y[m], cal[m]), RMSE(y[m], cal[m]), MAE(y[m], cal[m])))

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "final_test_predictions.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "location", "LAI_measured", "LAI_pred_raw_5seed",
                    "LAI_pred_final_calibrated"])
        for i in range(len(ids)):
            w.writerow([ids[i], loc[i], "%.3f" % y[i], "%.3f" % raw[i], "%.3f" % cal[i]])
    print("\nwrote %s (%d regions)" % (path, len(ids)))


if __name__ == "__main__":
    main()
