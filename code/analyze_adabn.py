"""AdaBN: does recomputing BatchNorm statistics on the target site fix cross-site failure?

5.12 showed that a model trained on one site scores R2 well below zero on the other.
A large part of that gap is expected to be BatchNorm domain shift: the running
mean/variance were accumulated on the source site's images only.

AdaBN (Li et al., 2016) recomputes the BN statistics over the target-domain images
while leaving every learned weight untouched. No labels are used, so this is a
transductive test-time adaptation and must be declared as such in the paper.

The script reports, per cross-site run:
  * source BN statistics (the model as trained)
  * target-adapted BN statistics (cumulative average over the test images)
and, as a sanity check, the same procedure on the in-distribution `basic` split,
where it should be close to a no-op.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import RUNS_DIR
from data import RegionDataset
from model import MultiViewRegressor

BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def R2(y, p):
    return 1.0 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def build(cfg, prior_dim):
    return MultiViewRegressor(
        arch=cfg["arch"], pretrained=False, n_views=4, dropout=cfg["dropout"],
        hidden_dim=cfg["hidden_dim"], attn_dim=cfg.get("attn_dim", 128),
        aux_head=cfg.get("aux_head", True), pool=cfg.get("pool", "attn"),
        gate_hidden=cfg.get("gate_hidden", 128),
        multi_scale=cfg.get("multi_scale", False), small_scale=cfg.get("small_scale", 0.75),
        prior_dim=prior_dim, prior_hidden=cfg.get("prior_hidden", 64),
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


def bn_modules(model):
    return [m for m in model.modules() if isinstance(m, BN_TYPES)]


def reset_bn(model, last_n=-1):
    """Reset the statistics of the last `last_n` BN layers (-1 = all of them)."""
    mods = bn_modules(model)
    if last_n is not None and last_n >= 0:
        mods = mods[len(mods) - last_n:] if last_n else []
    for m in mods:
        m.reset_running_stats()
        m.momentum = None          # cumulative moving average over the target set
    return mods


def bn_train_mode(model, mods=None):
    model.eval()
    for m in (bn_modules(model) if mods is None else mods):
        m.train()


def evaluate(model, loader, device):
    model.eval()
    ys, ps, locs = [], [], []
    with torch.no_grad():
        for batch in loader:
            views = batch["views"].to(device)
            prior = batch["prior"].to(device) if model.prior_branch is not None else None
            main, _, _, _, _ = model(views, prior)
            ys.append(batch["lai"].numpy())
            ps.append(main.cpu().numpy())
            locs.append(np.array(batch["location"]))
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(locs)


def adapt(model, loader, device, passes=1, last_n=-1):
    mods = reset_bn(model, last_n)
    bn_train_mode(model, mods)
    with torch.no_grad():
        for _ in range(passes):
            for batch in loader:
                views = batch["views"].to(device)
                prior = batch["prior"].to(device) if model.prior_branch is not None else None
                model(views, prior)


def load_run(run_name, ckpt, device, split_override=None):
    run_dir = RUNS_DIR / run_name
    cfg = json.load(open(run_dir / "config.json", encoding="utf-8"))
    split_dir = Path(split_override) if split_override else Path(cfg["split_dir"])
    dataset = RegionDataset(split_dir / "test.csv", cfg["image_size"], train=False,
                            aug_mode=cfg.get("aug_mode", "preserve"),
                            prior_csv=cfg.get("prior_csv") if cfg.get("use_prior") else None,
                            resample=cfg.get("resample", "bilinear"))
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"])
    model = build(cfg, dataset.prior_dim).to(device)
    state = torch.load(run_dir / ckpt, map_location="cpu")
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    return model, loader, cfg


def report(tag, before, after):
    y, p0, loc = before
    _, p1, _ = after
    print("  %-22s R2 %7.4f -> %7.4f   (delta %+.4f)   RMSE %.4f -> %.4f"
          % (tag, R2(y, p0), R2(y, p1), R2(y, p1) - R2(y, p0),
             float(np.sqrt(((p0 - y) ** 2).mean())), float(np.sqrt(((p1 - y) ** 2).mean()))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="last.pt")
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--seeds", default="42,43,44",
                        help="comma separated seeds; 45/46 exist for cross_yd2al only")
    parser.add_argument("--fractions", default="",
                        help="comma separated fractions of the deepest BN layers to adapt, "
                             "e.g. 0.25,0.5,1.0 (default: run the standard full adaptation)")
    args = parser.parse_args()
    seeds = tuple(int(x) for x in args.seeds.split(',') if x.strip())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.fractions:
        fracs = [float(x) for x in args.fractions.split(",")]
        print("=== partial AdaBN: adapting the deepest x%% of BN layers ===")
        print("  direction/seed      " + "  ".join("x=%.2f" % f for f in fracs))
        for direction in ("cross_al2yd", "cross_yd2al"):
            for sd in seeds:
                run = "%s_s%d" % (direction, sd)
                try:
                    model, loader, _ = load_run(run, args.ckpt, device)
                except FileNotFoundError:
                    print("  %-20s missing" % run)
                    continue
                y, p0, _ = evaluate(model, loader, device)
                n_bn = len(bn_modules(model))
                cells = []
                for f in fracs:
                    model2, loader2, _ = load_run(run, args.ckpt, device)
                    last_n = 0 if f <= 0 else max(1, int(round(f * n_bn)))
                    adapt(model2, loader2, device, passes=args.passes, last_n=last_n)
                    _, p1, _ = evaluate(model2, loader2, device)
                    cells.append("%.4f(%+.3f)" % (R2(y, p1), R2(y, p1) - R2(y, p0)))
                print("  %-20s baseline %.4f   %s" % (run, R2(y, p0), "  ".join(cells)))
        return

    print("=== cross-site: source BN -> target-adapted BN (AdaBN) ===")
    for direction in ("cross_al2yd", "cross_yd2al"):
        for sd in seeds:
            run = "%s_s%d" % (direction, sd)
            try:
                model, loader, _ = load_run(run, args.ckpt, device)
            except FileNotFoundError:
                print("  %-22s missing" % run)
                continue
            before = evaluate(model, loader, device)
            adapt(model, loader, device, passes=args.passes)
            after = evaluate(model, loader, device)
            report(run, before, after)

    print("\n=== sanity: in-distribution basic split (should be ~no change) ===")
    for sd, run in ((42, "v9_effb2"), (43, "v9_effb2_seed43"), (44, "v9_effb2_seed44")):
        model, loader, _ = load_run(run, args.ckpt, device)
        before = evaluate(model, loader, device)
        adapt(model, loader, device, passes=args.passes)
        after = evaluate(model, loader, device)
        report(run, before, after)
        y, p0, loc = before
        _, p1, _ = after
        for L in ("AL", "YD"):
            m = loc == L
            print("      %s R2 %.4f -> %.4f" % (L, R2(y[m], p0[m]), R2(y[m], p1[m])))


if __name__ == "__main__":
    main()
