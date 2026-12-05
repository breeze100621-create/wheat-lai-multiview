"""Joint prediction with two different backbones.

Each model type is first averaged over its own seeds (seed ensembling removes the
checkpoint/initialisation noise), then the two model-level predictions are mixed
with a weight w. To avoid tuning on the test set, w is selected on the VALIDATION
split and then applied unchanged to the test split.

Usage:
    python code/dual_ensemble.py --pair effb2:resnet18
    python code/dual_ensemble.py --pair effb2:mobilenetv3 --ckpt last
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import RUNS_DIR
from metrics import compute_metrics

# model key -> runs belonging to that model (all seeds, same recipe)
MODEL_RUNS = {
    "effb2": ["v9_effb2", "v9_effb2_seed43", "v9_effb2_seed44"],
    "resnet18": ["v6_box_resample", "v7_box_seed43", "v7_box_seed44"],
    "mobilenetv3": ["v9_mnv3", "v9_mnv3_seed43", "v9_mnv3_seed44"],
    "effb0": ["v9_effb0", "v9_effb0_seed43", "v9_effb0_seed44"],
    "densenet121": ["v9_densenet121", "v9_densenet121_seed43", "v9_densenet121_seed44"],
    "resnet34": ["v9_resnet34", "v9_resnet34_seed43", "v9_resnet34_seed44"],
}

WEIGHT_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def load_reference(model, ckpt, split):
    first = MODEL_RUNS[model][0]
    frame = pd.read_csv(RUNS_DIR / first / ("%s_%s_predictions.csv" % (ckpt, split)),
                        encoding="utf-8-sig")
    return frame.set_index("sample_id").sort_index()[["LAI", "group", "location"]]


def predict(model, ckpt, split):
    ref = load_reference(model, ckpt, split)
    preds = []
    for run in MODEL_RUNS[model]:
        frame = pd.read_csv(RUNS_DIR / run / ("%s_%s_predictions.csv" % (ckpt, split)),
                            encoding="utf-8-sig")
        preds.append(frame.set_index("sample_id").sort_index()["pred"])
    out = ref.copy()
    out["pred"] = pd.concat(preds, axis=1).mean(axis=1).values
    return out


def score(frame):
    m = compute_metrics(frame["LAI"].to_numpy(), frame["pred"].to_numpy())
    m["per_location"] = {
        loc: compute_metrics(sub["LAI"].to_numpy(), sub["pred"].to_numpy())
        for loc, sub in frame.groupby("location")
    }
    return m


def main():
    parser = argparse.ArgumentParser(description="Two-backbone joint prediction")
    parser.add_argument("--pair", required=True, help="e.g. effb2:resnet18")
    parser.add_argument("--ckpt", default="last", choices=["last", "best"])
    args = parser.parse_args()

    left, right = args.pair.split(":")
    for key in (left, right):
        if key not in MODEL_RUNS:
            raise SystemExit("unknown model key %s (known: %s)" % (key, ", ".join(MODEL_RUNS)))

    val = {k: predict(k, args.ckpt, "val") for k in (left, right)}
    test = {k: predict(k, args.ckpt, "test") for k in (left, right)}

    # pick the mixing weight on the VALIDATION split only
    rows = []
    for w in WEIGHT_GRID:
        mixed = val[left].copy()
        mixed["pred"] = w * val[left]["pred"].values + (1 - w) * val[right]["pred"].values
        rows.append((float(w), score(mixed)["R2"], score(mixed)["RMSE"]))
    grid = pd.DataFrame(rows, columns=["w_left", "val_R2", "val_RMSE"])
    best_w = float(grid.loc[grid["val_R2"].idxmax(), "w_left"])

    out_dir = RUNS_DIR / ("dual_%s_%s_%s" % (left, right, args.ckpt))
    out_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out_dir / "weight_grid_val.csv", index=False, encoding="utf-8-sig")

    report = {
        "pair": [left, right],
        "checkpoint": args.ckpt,
        "n_seeds_per_model": {k: len(MODEL_RUNS[k]) for k in (left, right)},
        "weight_selected_on_val": best_w,
        "single": {}, "dual": {},
    }
    for k in (left, right):
        report["single"][k] = {"val": score(val[k]), "test": score(test[k])}

    for label, w in (("w_val_selected", best_w), ("w_equal", 0.5)):
        mixed_test = test[left].copy()
        mixed_test["pred"] = w * test[left]["pred"].values + (1 - w) * test[right]["pred"].values
        mixed_val = val[left].copy()
        mixed_val["pred"] = w * val[left]["pred"].values + (1 - w) * val[right]["pred"].values
        report["dual"][label] = {"w": w, "val": score(mixed_val), "test": score(mixed_test)}
        mixed_test.to_csv(out_dir / ("test_predictions_%s.csv" % label), index=False,
                          encoding="utf-8-sig")

    with open(out_dir / "metrics_dual.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print("pair = %s + %s   (each seed-averaged, %d seeds)"
          % (left, right, len(MODEL_RUNS[left])))
    print("weight w(%s) selected on val = %.2f\n" % (left, best_w))
    print("%-26s %-8s %-8s %-8s %-8s" % ("model", "test R2", "RMSE", "AL", "YD"))
    for k in (left, right):
        t = report["single"][k]["test"]
        print("%-26s %-8.4f %-8.4f %-8.4f %-8.4f"
              % (k, t["R2"], t["RMSE"], t["per_location"]["AL"]["R2"],
                 t["per_location"]["YD"]["R2"]))
    for label in ("w_val_selected", "w_equal"):
        t = report["dual"][label]["test"]
        print("%-26s %-8.4f %-8.4f %-8.4f %-8.4f"
              % ("DUAL (%s, w=%.2f)" % (label, report["dual"][label]["w"]),
                 t["R2"], t["RMSE"], t["per_location"]["AL"]["R2"],
                 t["per_location"]["YD"]["R2"]))
    print("\nsaved -> %s" % out_dir)


if __name__ == "__main__":
    main()
