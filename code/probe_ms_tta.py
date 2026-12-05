"""Inference-time multi-scale TTA probe.

No retraining: the saved fold checkpoints are evaluated at several input
resolutions and the predictions are averaged. This is different from the
training-time multi-scale fusion that already failed (v3_ms512_384).

Usage:
    python code/probe_ms_tta.py --model cv_resnet18 --scales 320 384 448
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import RUNS_DIR
from data import RegionDataset
from metrics import compute_metrics
from model import MultiViewRegressor
from train import TTA_MODES, predict_loader


def load_model(run_dir, device):
    with open(run_dir / "config.json", "r", encoding="utf-8-sig") as fh:
        cfg = json.load(fh)
    model = MultiViewRegressor(
        arch=cfg.get("arch", "resnet18"), pretrained=False, n_views=4,
        dropout=cfg.get("dropout", 0.35), hidden_dim=cfg.get("hidden_dim", 256),
        attn_dim=cfg.get("attn_dim", 128), aux_head=cfg.get("aux_head", True),
        pool=cfg.get("pool", "attn"), multi_scale=cfg.get("multi_scale", False),
        small_scale=cfg.get("small_scale", 0.75), prior_dim=0,
        pool_stride=cfg.get("pool_stride", 2), last_stride=cfg.get("last_stride", 2),
        dino_dense=cfg.get("dino_dense", False), unfreeze_blocks=0,
    ).to(device)
    state = torch.load(run_dir / "last.pt", map_location="cpu")
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model, cfg


def predict_at(model, cfg, split_csv, size, device, amp):
    dataset = RegionDataset(split_csv, size, train=False,
                            aug_mode=cfg.get("aug_mode", "preserve"),
                            resample=cfg.get("resample", "bilinear"))
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    frame, _ = predict_loader(model, loader, device, amp, tta_modes=tuple(TTA_MODES.keys()))
    return frame.set_index("sample_id").sort_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cv_resnet18")
    parser.add_argument("--scales", nargs="+", type=int, default=[320, 384, 448])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_scale = {s: [] for s in args.scales}
    labels = None

    for k in range(1, 6):
        run_dir = RUNS_DIR / ("%s_f%d" % (args.model, k))
        model, cfg = load_model(run_dir, device)
        split_csv = run_dir.parent.parent / "data" / "splits" / "cv5" / ("fold%d" % k) / "test.csv"
        if not split_csv.exists():
            split_csv = (run_dir / "config.json").parent
        # resolve fold split from the saved config
        with open(run_dir / "config.json", "r", encoding="utf-8-sig") as fh:
            fold_dir = cfg["split_dir"]
        split_csv = str(fold_dir) + "/test.csv"
        for size in args.scales:
            frame = predict_at(model, cfg, split_csv, size, device, True)
            per_scale[size].append(frame)
        print("fold %d done" % k)

    mixed = {}
    for size in args.scales:
        mixed[size] = pd.concat(per_scale[size]).sort_values("sample_id")

    ref = mixed[args.scales[0]]
    print("\n=== %s : single-scale vs multi-scale TTA (243-region OOF) ===" % args.model)
    preds = {}
    for size in args.scales:
        f = mixed[size]
        m = compute_metrics(f["LAI"].to_numpy(), f["pred"].to_numpy())
        preds[size] = f["pred"].to_numpy()
        print("%-8s R2=%.4f RMSE=%.4f MAE=%.4f" % ("@%d" % size, m["R2"], m["RMSE"], m["MAE"]))
    avg = np.mean(np.stack([preds[s] for s in args.scales], axis=0), axis=0)
    m = compute_metrics(ref["LAI"].to_numpy(), avg)
    print("%-8s R2=%.4f RMSE=%.4f MAE=%.4f" % ("MEAN", m["R2"], m["RMSE"], m["MAE"]))
    out = pd.DataFrame({"sample_id": ref.index, "LAI": ref["LAI"].values,
                        "location": ref["location"].values, "pred": avg})
    out.to_csv(RUNS_DIR / args.model / "oof_ms_tta.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
