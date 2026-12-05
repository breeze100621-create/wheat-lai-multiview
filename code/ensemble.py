"""Seed ensemble evaluator.

Two variance sources are addressed here:

* checkpoint choice -- we use the *last* checkpoint (cosine-annealing endpoint)
  instead of the validation-selected best, so no validation information leaks
  into the reported number;
* seed noise          -- predictions of independent runs are averaged.

Usage:
    python code/ensemble.py
    python code/ensemble.py --ckpt last --runs v2_attn_aux_tta v2_seed43 v2_seed44
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import RUNS_DIR
from metrics import compute_metrics

DEFAULT_RUNS = ("v2_attn_aux_tta", "v2_seed43", "v2_seed44")


def load_predictions(runs, ckpt, split):
    frames = {}
    for run in runs:
        path = RUNS_DIR / run / ("%s_%s_predictions.csv" % (ckpt, split))
        if not path.exists():
            raise FileNotFoundError("missing predictions: %s" % path)
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frames[run] = frame.set_index("sample_id").sort_index()
    return frames


def ensemble_frame(frames):
    """Average the per-seed predictions for every region."""
    stacked = pd.concat({run: f["pred"] for run, f in frames.items()}, axis=1)
    reference = next(iter(frames.values()))
    out = pd.DataFrame(
        {
            "LAI": reference["LAI"],
            "group": reference["group"],
            "location": reference["location"],
            "pred_mean": stacked.mean(axis=1),
            "pred_median": stacked.median(axis=1),
            "pred_std": stacked.std(axis=1),
        }
    )
    out["pred"] = out["pred_mean"]
    return out


def evaluate(frame, label):
    m = compute_metrics(frame["LAI"].to_numpy(), frame["pred"].to_numpy())
    m["per_location"] = {
        loc: compute_metrics(sub["LAI"].to_numpy(), sub["pred"].to_numpy())
        for loc, sub in frame.groupby("location")
    }
    m["label"] = label
    return m


def save_scatter(frames_pred, out_png):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, column in zip(axes, ("pred", "pred_std")):
        if column == "pred":
            ax.scatter(frames_pred["LAI"], frames_pred["pred"], s=20, alpha=0.8)
            lo = float(min(frames_pred["LAI"].min(), frames_pred["pred"].min()))
            hi = float(max(frames_pred["LAI"].max(), frames_pred["pred"].max()))
            ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
            m = compute_metrics(frames_pred["LAI"].to_numpy(), frames_pred["pred"].to_numpy())
            ax.set_title("3-seed ensemble (last ckpt)")
            ax.text(0.05, 0.92, "R2=%.4f\nRMSE=%.4f" % (m["R2"], m["RMSE"]),
                    transform=ax.transAxes, va="top")
            ax.set_xlabel("Measured LAI")
            ax.set_ylabel("Predicted LAI")
        else:
            ax.scatter(frames_pred["LAI"], frames_pred["pred_std"], s=20, alpha=0.8, color="tab:orange")
            ax.set_xlabel("Measured LAI")
            ax.set_ylabel("seed spread (SD of 3 predictions)")
            ax.set_title("Inter-seed disagreement")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Ensemble predictions of several runs")
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    parser.add_argument("--ckpt", default="last", choices=["last", "best"])
    parser.add_argument("--out-name", default=None)
    args = parser.parse_args()

    out_name = args.out_name or ("ensemble_%s_%dseed" % (args.ckpt, len(args.runs)))
    out_dir = RUNS_DIR / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"runs": list(args.runs), "checkpoint": args.ckpt}
    for split in ("val", "test"):
        frames = load_predictions(args.runs, args.ckpt, split)
        report[split] = {"single": {}, "ensemble": {}}
        for run, frame in frames.items():
            report[split]["single"][run] = evaluate(frame, run)
        ens = ensemble_frame(frames)
        report[split]["ensemble"]["mean"] = evaluate(ens, "mean")
        ens_med = ens.copy()
        ens_med["pred"] = ens_med["pred_median"]
        report[split]["ensemble"]["median"] = evaluate(ens_med, "median")
        report[split]["inter_seed_sd_mean"] = float(ens["pred_std"].mean())

        if split == "test":
            ens.sort_index().to_csv(out_dir / "test_predictions_ensemble.csv", index=False,
                                    encoding="utf-8-sig")
            save_scatter(ens, out_dir / "ensemble_scatter.png")

    with open(out_dir / "metrics_ensemble.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    rows = []
    for split in ("val", "test"):
        for run, m in report[split]["single"].items():
            rows.append([split, run, m["R2"], m["RMSE"], m["MAE"], m["rRMSE_pct"], m["bias"]])
        for name in ("mean", "median"):
            m = report[split]["ensemble"][name]
            rows.append([split, "ens_%s" % name, m["R2"], m["RMSE"], m["MAE"], m["rRMSE_pct"], m["bias"]])
    table = pd.DataFrame(rows, columns=["split", "model", "R2", "RMSE", "MAE", "rRMSE_pct", "bias"])
    table.to_csv(out_dir / "metrics_ensemble.csv", index=False, encoding="utf-8-sig")

    print("checkpoint = %s, runs = %s" % (args.ckpt, ", ".join(args.runs)))
    print(table.to_string(index=False, float_format=lambda v: "%.4f" % v))
    print("\ninter-seed prediction SD (test): %.4f" % report["test"]["inter_seed_sd_mean"])
    print("saved -> %s" % out_dir)


if __name__ == "__main__":
    main()
