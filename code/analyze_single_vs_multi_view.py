"""Single-view vs four-view: how much does multi-view fusion actually buy?

The aux head already predicts LAI from every view separately, so the ablation needs
no retraining: one forward pass per seed yields the four per-view predictions, their
plain mean (late fusion) and the attention-fused prediction (the model's real output).

Reported per seed and averaged, overall and per location:
  * each single view on its own
  * the arithmetic mean of the four single-view predictions
  * the learned attention fusion
This isolates "is the gain from choosing the best view, or from averaging four noisy
measurements?" -- 5.29 already showed the attention weights collapse to near-uniform,
which predicts that plain averaging should be about as good as the learned fusion.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import RUNS_DIR
from data import RegionDataset
from model import MultiViewRegressor

SEEDS = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44",
         45: "v9_effb2_seed45", 46: "v9_effb2_seed46"}


def R2(y, p):
    return 1.0 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def build(cfg, dataset):
    return MultiViewRegressor(
        arch=cfg["arch"], pretrained=False, n_views=4, dropout=cfg["dropout"],
        hidden_dim=cfg["hidden_dim"], attn_dim=cfg.get("attn_dim", 128),
        aux_head=cfg.get("aux_head", True), pool=cfg.get("pool", "attn"),
        gate_hidden=cfg.get("gate_hidden", 128),
        multi_scale=cfg.get("multi_scale", False), small_scale=cfg.get("small_scale", 0.75),
        prior_dim=dataset.prior_dim, prior_hidden=cfg.get("prior_hidden", 64),
        prior_out=cfg.get("prior_out", 32),
        pool_stride=cfg.get("pool_stride", 2), last_stride=cfg.get("last_stride", 2),
        dino_dense=cfg.get("dino_dense", False), unfreeze_blocks=cfg.get("unfreeze_blocks", 0),
        n_bins=cfg.get("n_bins", 0), drop_path_rate=cfg.get("drop_path_rate", 0.0),
        trainable_stages=cfg.get("trainable_stages", 0),
        spatial_attn=cfg.get("spatial_attn", False), pool_mode=cfg.get("pool_mode", "avg"),
        gem_p=cfg.get("gem_p", 3.0), coverage_pool=cfg.get("coverage_pool", False),
        grad_checkpoint=cfg.get("grad_checkpoint", False),
        var_head=cfg.get("var_head", False),
    )


def run_seed(seed, run_name, ckpt, device):
    run_dir = RUNS_DIR / run_name
    cfg = json.load(open(run_dir / "config.json", encoding="utf-8"))
    split_dir = Path(cfg["split_dir"])
    dataset = RegionDataset(split_dir / "test.csv", cfg["image_size"], train=False,
                            aug_mode=cfg.get("aug_mode", "preserve"),
                            prior_csv=cfg.get("prior_csv") if cfg.get("use_prior") else None,
                            resample=cfg.get("resample", "bilinear"))
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"])
    model = build(cfg, dataset).to(device)
    state = torch.load(run_dir / ckpt, map_location="cpu")
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    model.eval()

    ys, per_view, fused, locs = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            views = batch["views"].to(device)
            prior = batch["prior"].to(device) if model.prior_branch is not None else None
            main, aux, _, _, _ = model(views, prior)
            ys.append(batch["lai"].numpy())
            locs.append(np.array(batch["location"]))
            fused.append(main.cpu().numpy())
            per_view.append(aux.cpu().numpy())
    y = np.concatenate(ys)
    loc = np.concatenate(locs)
    fused = np.concatenate(fused)
    per_view = np.concatenate(per_view, axis=0)          # (n, 4)
    mean4 = per_view.mean(axis=1)
    return y, loc, per_view, mean4, fused


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="last.pt")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for seed, run in SEEDS.items():
        try:
            y, loc, pv, mean4, fused = run_seed(seed, run, args.ckpt, device)
        except FileNotFoundError:
            print("skip seed %d (missing)" % seed)
            continue
        r = {"seed": seed, "I1": R2(y, pv[:, 0]), "I2": R2(y, pv[:, 1]),
             "I3": R2(y, pv[:, 2]), "I4": R2(y, pv[:, 3]),
             "mean4": R2(y, mean4), "fused": R2(y, fused)}
        for L in ("AL", "YD"):
            m = loc == L
            for k, v in (("I1", pv[m, 0]), ("I2", pv[m, 1]), ("I3", pv[m, 2]),
                         ("I4", pv[m, 3]), ("mean4", mean4[m]), ("fused", fused[m])):
                r["%s_%s" % (L, k)] = R2(y[m], v)
        rows.append(r)

    keys = ("I1", "I2", "I3", "I4", "mean4", "fused")
    print("\n=== per-seed R2 (last checkpoint, no TTA) ===")
    print("%-6s %s" % ("seed", " ".join("%8s" % k for k in keys)))
    for r in rows:
        print("%-6d %s" % (r["seed"], " ".join("%8.4f" % r[k] for k in keys)))

    print("\n=== 5-seed mean ===")
    for subset in ("", "AL_", "YD_"):
        line = []
        for k in keys:
            v = [r[subset + k] for r in rows]
            line.append("%s=%.4f+-%.3f" % (k, np.mean(v), np.std(v, ddof=1)))
        print("  %-4s %s" % (subset.rstrip("_") or "ALL", "  ".join(line)))
    best_single = [max(r[k] for k in ("I1", "I2", "I3", "I4")) for r in rows]
    print("\n  multi-view gain (mean4 - best single view): %+.4f"
          % np.mean([r["mean4"] - b for r, b in zip(rows, best_single)]))
    print("  multi-view gain (mean4 - average single view): %+.4f"
          % np.mean([r["mean4"] - np.mean([r[k] for k in ("I1", "I2", "I3", "I4")]) for r in rows]))
    print("  learned fusion vs plain mean (fused - mean4): %+.4f"
          % np.mean([r["fused"] - r["mean4"] for r in rows]))


if __name__ == "__main__":
    main()
