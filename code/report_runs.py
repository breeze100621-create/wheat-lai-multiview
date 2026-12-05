"""Summarise every completed run under runs/ into one comparison table."""
import argparse
import json
from pathlib import Path

from config import RUNS_DIR


def collect(runs_dir):
    rows = []
    for metrics_path in sorted(Path(runs_dir).glob("*/metrics.json")):
        with open(metrics_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        with open(metrics_path.parent / "config.json", "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        # v2 runs store {"best": {...}, "last": {...}}; v1 runs stored the flat layout.
        run_name = data.get("run_name") or metrics_path.parent.name
        elapsed = data.get("elapsed_sec", 0)
        block = data.get("best", data)
        row = {
            "run": run_name,
            "best_epoch": block.get("best_epoch", block.get("epoch")),
            "minutes": round(elapsed / 60.0, 1),
            "image_size": cfg.get("image_size"),
            "batch_size": cfg.get("batch_size"),
            "ms": "%.2f" % cfg["small_scale"] if cfg.get("multi_scale") else "-",
            "prior": "on" if cfg.get("use_prior") else "-",
            "loss": cfg.get("loss"),
            "seed": cfg.get("seed"),
        }
        for split in ("val", "test"):
            m = block.get(split, {})
            row[split + "_n"] = m.get("n")
            row[split + "_R2"] = round(m.get("R2", float("nan")), 4)
            row[split + "_RMSE"] = round(m.get("RMSE", float("nan")), 4)
            row[split + "_MAE"] = round(m.get("MAE", float("nan")), 4)
            row[split + "_rRMSE"] = round(m.get("rRMSE_pct", float("nan")), 2)
        last_block = data.get("last", {})
        row["last_test_R2"] = round(last_block.get("test", {}).get("R2", float("nan")), 4)
        row["last_test_RMSE"] = round(last_block.get("test", {}).get("RMSE", float("nan")), 4)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compare all runs")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR))
    parser.add_argument("--csv", default=None, help="optional path to save the table as csv")
    args = parser.parse_args()

    rows = collect(args.runs_dir)
    if not rows:
        print("no completed runs found")
        return

    import pandas as pd

    df = pd.DataFrame(rows)
    cols = [
        "run", "best_epoch", "minutes", "image_size", "batch_size", "ms", "prior", "loss", "seed",
        "val_n", "val_R2", "val_RMSE", "val_MAE",
        "test_n", "test_R2", "test_RMSE", "test_MAE", "test_rRMSE",
        "last_test_R2", "last_test_RMSE",
    ]
    df = df[cols]
    with pd.option_context("display.width", 240, "display.max_columns", None):
        print(df.to_string(index=False))
    if args.csv:
        df.to_csv(args.csv, index=False, encoding="utf-8-sig")
        print("\nsaved: %s" % args.csv)


if __name__ == "__main__":
    main()
