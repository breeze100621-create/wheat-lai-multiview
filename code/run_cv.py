"""Run region-level 5-fold cross-validation and aggregate out-of-fold metrics.

Each fold is trained by the normal training script (subprocess), so the folds are
evaluated with exactly the same pipeline as the single-split experiments. The
per-region test predictions of the five folds are then concatenated into one
out-of-fold (OOF) prediction set covering all 243 regions, which is the number
that should be quoted in the thesis.

Usage:
    python code/run_cv.py --name cv5_base --ckpt last
    python code/run_cv.py --name cv5_reg --ckpt last --extra "{\"dropout\": 0.35}"
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import PROJECT_ROOT, RUNS_DIR, SPLIT_DIR
from metrics import compute_metrics

CODE_DIR = Path(__file__).resolve().parent


def train_fold(cfg_path, fold_dir, run_name, extra):
    cfg = {
        "split_dir": str(fold_dir),
        "image_size": 384,
        "batch_size": 8,
        "epochs": 60,
        "patience": 99,
        "num_workers": 0,
        "dropout": 0.35,
        "weight_decay": 0.001,
        "resample": "box",
        "aug_mode": "preserve",
        "backbone_lr": 1e-4,
        "head_lr": 1e-3,
        "unfreeze_blocks": -1,
        "tta": True,
        "run_name": run_name,
    }
    cfg.update(extra)
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    cmd = [sys.executable, str(CODE_DIR / "train.py"), "--config", str(cfg_path)]
    print(">>> %s" % " ".join(cmd))
    subprocess.check_call(cmd)


def main():
    parser = argparse.ArgumentParser(description="5-fold CV with OOF aggregation")
    parser.add_argument("--name", required=True, help="experiment name, runs are <name>_f1..f5")
    parser.add_argument("--split-root", default=str(SPLIT_DIR / "cv5"))
    parser.add_argument("--ckpt", default="last", choices=["last", "best"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--extra", default="{}", help="json dict of extra config overrides")
    parser.add_argument("--arch", default="resnet18", help="backbone: resnet18 or timm:<name>")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-train", action="store_true", help="only aggregate existing runs")
    args = parser.parse_args()

    extra = json.loads(args.extra)
    extra.setdefault("arch", args.arch)
    extra.setdefault("seed", args.seed)
    split_root = Path(args.split_root)
    out_dir = RUNS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = PROJECT_ROOT / "configs" / ("%s_fold.json" % args.name)

    frames = []
    for fold in range(1, args.folds + 1):
        run_name = "%s_f%d" % (args.name, fold)
        run_dir = RUNS_DIR / run_name
        if not args.skip_train:
            if (run_dir / "metrics.json").exists():
                print("[skip] %s already finished" % run_name)
            else:
                train_fold(cfg_path, split_root / ("fold%d" % fold), run_name, extra)
        pred = run_dir / ("%s_test_predictions.csv" % args.ckpt)
        frame = pd.read_csv(pred, encoding="utf-8-sig")
        frame["fold"] = fold
        frames.append(frame)

    oof = pd.concat(frames, ignore_index=True).sort_values("sample_id")
    if oof["sample_id"].duplicated().any():
        raise RuntimeError("a region appears in more than one fold's test set")
    oof.to_csv(out_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")

    per_fold = {}
    for fold, sub in oof.groupby("fold"):
        per_fold[int(fold)] = compute_metrics(sub["LAI"].to_numpy(), sub["pred"].to_numpy())
    overall = compute_metrics(oof["LAI"].to_numpy(), oof["pred"].to_numpy())
    overall["per_location"] = {
        loc: compute_metrics(sub["LAI"].to_numpy(), sub["pred"].to_numpy())
        for loc, sub in oof.groupby("location")
    }
    fold_r2 = np.array([per_fold[f]["R2"] for f in sorted(per_fold)])
    fold_rmse = np.array([per_fold[f]["RMSE"] for f in sorted(per_fold)])

    report = {
        "experiment": args.name,
        "checkpoint": args.ckpt,
        "extra": extra,
        "n_regions": int(len(oof)),
        "oof": overall,
        "oof_per_location": overall["per_location"],
        "fold_R2_mean": float(fold_r2.mean()),
        "fold_R2_std": float(fold_r2.std(ddof=1)),
        "fold_RMSE_mean": float(fold_rmse.mean()),
        "fold_RMSE_std": float(fold_rmse.std(ddof=1)),
        "per_fold": per_fold,
    }
    with open(out_dir / "metrics_oof.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    print("\n=== %s (OOF, %s) ===" % (args.name, args.ckpt))
    print("regions: %d" % len(oof))
    print("OOF  R2=%.4f RMSE=%.4f MAE=%.4f rRMSE=%.2f%% r=%.4f bias=%+.4f"
          % (overall["R2"], overall["RMSE"], overall["MAE"], overall["rRMSE_pct"],
             overall["pearson_r"], overall["bias"]))
    for loc, m in overall["per_location"].items():
        print("  %-3s R2=%.4f RMSE=%.4f (n=%d)" % (loc, m["R2"], m["RMSE"], m["n"]))
    print("per-fold R2: mean=%.4f sd=%.4f | %s"
          % (fold_r2.mean(), fold_r2.std(ddof=1), np.round(fold_r2, 4).tolist()))
    print("per-fold RMSE: mean=%.4f sd=%.4f | %s"
          % (fold_rmse.mean(), fold_rmse.std(ddof=1), np.round(fold_rmse, 4).tolist()))
    print("saved -> %s" % out_dir)


if __name__ == "__main__":
    main()
