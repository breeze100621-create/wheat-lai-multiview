"""Monte-Carlo dropout uncertainty for one or more runs, at test time.

Kept as a separate script because it needs torch; the comparison table in
code/analyze_uq_baselines.py picks up the CSV it writes.

BatchNorm layers stay in eval mode (their running statistics are part of the trained
model); only nn.Dropout modules are switched back to train mode, which is the standard
MC-dropout protocol.

Usage:
    python code/mc_dropout_eval.py noise_nll_sem_s42 --passes 30 --split test
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import RUNS_DIR
from data import RegionDataset
from model import MultiViewRegressor

MODEL_KEYS = ("arch", "dropout", "hidden_dim", "attn_dim", "aux_head", "pool", "gate_hidden",
              "multi_scale", "small_scale", "prior_hidden", "prior_out", "pool_stride",
              "last_stride", "dino_dense", "unfreeze_blocks", "n_bins", "drop_path_rate",
              "trainable_stages", "spatial_attn", "pool_mode", "gem_p", "coverage_pool",
              "grad_checkpoint", "mil_dim", "norm", "freq_dim", "bilinear_dim", "bilinear_out",
              "fpn_dim", "deform_refine", "pretrained_path", "var_head", "ct_enabled",
              "ct_dim", "ct_layers", "ct_heads", "ct_grid", "ct_pool")


def build(cfg, prior_dim):
    kwargs = {k: cfg[k] for k in MODEL_KEYS if k in cfg}
    kwargs.setdefault("pretrained", False)
    kwargs.setdefault("n_views", 4)
    kwargs["pretrained"] = False
    kwargs["prior_dim"] = prior_dim
    return MultiViewRegressor(**kwargs)


def enable_dropout(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--ckpt", default="last.pt")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--passes", type=int, default=30)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42,
                    help="MC dropout draws from the torch RNG, so the drop mask "
                         "sequence has to be seeded or the CSV differs on every run.")
    ap.add_argument("--seeds", default="42", 
                    help="comma-separated RNG seeds to average; pass several to report "
                         "a stable estimate instead of one stochastic draw")
    args = ap.parse_args()

    run_dir = Path(args.run)
    if not run_dir.exists():
        run_dir = RUNS_DIR / args.run
    cfg = json.load(open(run_dir / "config.json", encoding="utf-8"))
    split_dir = Path(cfg["split_dir"])

    if args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    ds = RegionDataset(split_dir / ("%s.csv" % args.split), cfg["image_size"], train=False,
                       aug_mode=cfg.get("aug_mode", "preserve"),
                       prior_csv=cfg.get("prior_csv") if cfg.get("use_prior") else None,
                       resample=cfg.get("resample", "bilinear"))
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg.get("num_workers", 0))

    model = build(cfg, ds.prior_dim).to(device)
    state = torch.load(run_dir / args.ckpt, map_location="cpu")["state_dict"]
    model.load_state_dict(state)
    model.eval()
    enable_dropout(model)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    def passes_once(n, seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        accum = None
        with torch.no_grad():
            for _ in range(n):
                outs = []
                for batch in loader:
                    x = batch["views"].to(device)
                    out = model(x)
                    outs.append(out[0].detach().cpu().numpy().ravel())
                p = np.concatenate(outs)
                accum = p[None, :] if accum is None else np.vstack([accum, p])
        return accum.mean(0), accum.std(0, ddof=1)

    # MC dropout is a stochastic estimator, so a single seed is one draw from a
    # distribution rather than the quantity the table is meant to report. The
    # repeated runs below give both the canonical estimate (the mean of the
    # per-seed sigma) and the spread a reader needs to judge it.
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    per_seed = [passes_once(args.passes, s) for s in seeds]
    if len(per_seed) > 1:
        mean = np.mean([m for m, _ in per_seed], axis=0)
        sd = np.mean([s for _, s in per_seed], axis=0)
        spreads = [float(s.mean()) for _, s in per_seed]
        print("per-seed mean predictive sd over %d seeds: %s"
              % (len(seeds), " ".join("%.4f" % v for v in spreads)))
    else:
        mean, sd = per_seed[0]

    ids = [r["sample_id"] for r in ds.regions]
    out = run_dir / ("mc_dropout_%s.csv" % args.split)
    with open(out, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "mean", "sd"])
        for i, m, s in zip(ids, mean, sd):
            w.writerow([i, "%.6f" % m, "%.6f" % s])
    print("%s: %d regions, %d passes, %d seed(s), mean predictive sd %.4f -> %s"
          % (run_dir.name, len(ids), args.passes, len(seeds), sd.mean(), out))


if __name__ == "__main__":
    main()
