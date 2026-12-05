"""Evaluate a saved checkpoint with and without test-time augmentation."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import RUNS_DIR
from data import RegionDataset
from train import TTA_MODES, predict_loader
from model import MultiViewRegressor


def main():
    parser = argparse.ArgumentParser(description="Evaluate a run directory")
    parser.add_argument("run", help="run name under runs/ or a path to a run directory")
    parser.add_argument("--ckpt", default="best.pt")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--split-dir", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run)
    if not run_dir.exists():
        run_dir = RUNS_DIR / args.run
    if not run_dir.exists():
        sys.exit("run directory not found: %s" % args.run)

    with open(run_dir / "config.json", "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    split_dir = Path(args.split_dir) if args.split_dir else Path(cfg["split_dir"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and cfg.get("amp", True)
    dataset = RegionDataset(split_dir / ("%s.csv" % args.split), cfg["image_size"], train=False,
                            aug_mode=cfg.get("aug_mode", "preserve"),
                            prior_csv=cfg.get("prior_csv") if cfg.get("use_prior") else None,
                            resample=cfg.get("resample", "bilinear"))
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    model = MultiViewRegressor(
        arch=cfg["arch"],
        pretrained=False,
        n_views=4,
        dropout=cfg["dropout"],
        hidden_dim=cfg["hidden_dim"],
        attn_dim=cfg.get("attn_dim", 128),
        aux_head=cfg.get("aux_head", True),
        pool=cfg.get("pool", "attn"),
        gate_hidden=cfg.get("gate_hidden", 128),
        multi_scale=cfg.get("multi_scale", False),
        small_scale=cfg.get("small_scale", 0.75),
        prior_dim=dataset.prior_dim,
        prior_hidden=cfg.get("prior_hidden", 64),
        prior_out=cfg.get("prior_out", 32),
        pool_stride=cfg.get("pool_stride", 2),
        last_stride=cfg.get("last_stride", 2),
        dino_dense=cfg.get("dino_dense", False),
        unfreeze_blocks=cfg.get("unfreeze_blocks", 0),
        n_bins=cfg.get("n_bins", 0),
        drop_path_rate=cfg.get("drop_path_rate", 0.0),
        trainable_stages=cfg.get("trainable_stages", 0),
        spatial_attn=cfg.get("spatial_attn", False),
        pool_mode=cfg.get("pool_mode", "avg"),
        gem_p=cfg.get("gem_p", 3.0),
        coverage_pool=cfg.get("coverage_pool", False),
        grad_checkpoint=cfg.get("grad_checkpoint", False),
        mil_dim=cfg.get("mil_dim", 64),
        norm=cfg.get("norm", "bn"),
        freq_dim=cfg.get("freq_dim", 0),
        bilinear_dim=cfg.get("bilinear_dim", 0),
        bilinear_out=cfg.get("bilinear_out", 64),
        fpn_dim=cfg.get("fpn_dim", 0),
        deform_refine=cfg.get("deform_refine", False),
        pretrained_path=cfg.get("pretrained_path", ""),
        var_head=cfg.get("var_head", False),
        ct_enabled=cfg.get("ct_enabled", False),
        ct_dim=cfg.get("ct_dim", 128),
        ct_layers=cfg.get("ct_layers", 1),
        ct_heads=cfg.get("ct_heads", 4),
        ct_grid=cfg.get("ct_grid", 6),
        ct_pool=cfg.get("ct_pool", "mean"),
    ).to(device)
    model.load_state_dict(torch.load(run_dir / args.ckpt, map_location="cpu")["state_dict"])
    model.eval()

    print("run=%s ckpt=%s split=%s (n=%d)" % (run_dir.name, args.ckpt, args.split, len(dataset)))
    for label, modes in (("no TTA", (0,)), ("TTA x%d" % len(TTA_MODES), tuple(TTA_MODES.keys()))):
        frame, m = predict_loader(model, loader, device, use_amp, tta_modes=modes)
        print(
            "%-8s R2=%.4f RMSE=%.4f MAE=%.4f rRMSE=%.2f%% r=%.4f bias=%+.4f"
            % (label, m["R2"], m["RMSE"], m["MAE"], m["rRMSE_pct"], m["pearson_r"], m["bias"])
        )
        out = run_dir / ("eval_%s_%s.csv" % (args.split, "tta" if len(modes) > 1 else "plain"))
        frame.sort_values("sample_id").to_csv(out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
