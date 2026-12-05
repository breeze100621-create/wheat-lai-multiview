"""Train the four-view canopy regressor on the basic region-level split."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import DATA_DIR, RUNS_DIR, SPLIT_DIR
from data import RegionDataset, load_prior_table
from metrics import compute_metrics
from model import MultiViewRegressor

DEFAULTS = {
    "split_dir": str(SPLIT_DIR / "basic"),
    "image_size": 384,
    "batch_size": 8,
    "epochs": 60,
    "backbone_lr": 1e-4,
    "head_lr": 1e-3,
    "weight_decay": 1e-4,
    "patience": 20,
    "val_smooth": 3,
    "num_workers": 4,
    "arch": "resnet18",
    "pretrained": True,
    "dino_dense": False,
    "unfreeze_blocks": 0,
    "drop_path_rate": 0.0,
    "trainable_stages": 0,
    "spatial_attn": False,
    "pool_mode": "avg",
    "gem_p": 3.0,
    "coverage_pool": False,
    "grad_checkpoint": False,
    "mil_dim": 64,
    "norm": "bn",
    "freq_dim": 0,
    "bilinear_dim": 0,
    "bilinear_out": 64,
    "fpn_dim": 0,
    "deform_refine": False,
    "pretrained_path": "",
    "ema_decay": 0.0,
    "var_head": False,
    "sem_supervision": 0.0,
    "label_weight": "none",
    "precision_csv": str(DATA_DIR / "features" / "region_label_precision.csv"),
    "ct_enabled": False,
    "ct_dim": 128,
    "ct_layers": 1,
    "ct_heads": 4,
    "ct_grid": 6,
    "ct_pool": "mean",
    "dropout": 0.2,
    "hidden_dim": 256,
    "attn_dim": 128,
    "aux_head": True,
    "aux_weight": 0.3,
    "aug_mode": "preserve",
    "pool": "attn",
    "gate_hidden": 128,
    "multi_scale": False,
    "small_scale": 0.75,
    "pool_stride": 2,
    "last_stride": 2,
    "resample": "bilinear",
    "use_prior": False,
    "prior_csv": str(DATA_DIR / "features" / "prior_region_features.csv"),
    "prior_hidden": 64,
    "prior_out": 32,
    "loss": "mse",
    "smoothl1_beta": 0.2,
    "barron_alpha": 1.0,
    "quantile": 0.5,
    "n_bins": 0,
    "cls_weight": 0.0,
    "cls_loss": "ce",
    "view_consistency": 0.0,
    "bin_weight": "none",
    "lds_sigma": 0.3,
    "crop_ratio": 0.92,
    "mixup_alpha": 0.0,
    "swa_start": 0,
    "target_transform": "none",
    "tta": True,
    "amp": True,
    "cudnn_benchmark": True,
    "seed": 42,
    "run_name": None,
}

TTA_MODES = {
    0: "identity",
    1: "hflip",
    2: "vflip",
    3: "hvflip",
    4: "rot90",
    5: "rot90_hflip",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path):
    cfg = dict(DEFAULTS)
    if path:
        with open(path, "r", encoding="utf-8-sig") as fh:
            user = json.load(fh)
        unknown = sorted(set(user) - set(DEFAULTS))
        if unknown:
            raise RuntimeError("unknown config keys: %s" % unknown)
        cfg.update(user)
    return cfg


def build_loader(split_csv, cfg, train):
    needs_precision = bool(cfg.get("var_head")) or cfg.get("label_weight") == "invvar"
    dataset = RegionDataset(split_csv, cfg["image_size"], train, aug_mode=cfg["aug_mode"],
                            prior_csv=cfg.get("prior_csv") if cfg.get("use_prior") else None,
                            resample=cfg.get("resample", "bilinear"),
                            crop_ratio=cfg.get("crop_ratio", 0.92),
                            precision_csv=cfg.get("precision_csv") if needs_precision else None)
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=train,
        num_workers=cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return dataset, loader


def apply_tta(views, mode):
    if mode == 0:
        return views
    if mode == 1:
        return torch.flip(views, dims=[-1])
    if mode == 2:
        return torch.flip(views, dims=[-2])
    if mode == 3:
        return torch.flip(views, dims=[-1, -2])
    if mode == 4:
        return torch.rot90(views, 1, dims=[-2, -1])
    if mode == 5:
        return torch.rot90(views, 1, dims=[-2, -1]).flip(-1)
    raise ValueError("unknown tta mode %s" % mode)


def make_target_transform(name):
    """Forward/inverse map between LAI space and the space the network regresses in.

    "log" compresses the high-LAI tail so the loss stops behaving like a relative
    error at large values, which counteracts the regression-to-the-mean shrinkage
    seen in the per-bin error breakdown.
    """
    if name in (None, "none"):
        return (lambda t: t), (lambda t: t)
    if name == "log":
        return torch.log, torch.exp
    if name == "sqrt":
        return torch.sqrt, lambda t: t.clamp_min(0).pow(2)
    raise ValueError("unknown target_transform: %s" % name)


class QuantileLoss(nn.Module):
    """Pinball loss, elementwise; q=0.5 is the L1/median objective."""

    def __init__(self, q=0.5):
        super().__init__()
        self.q = q

    def forward(self, pred, target):
        diff = target - pred
        return torch.max(self.q * diff, (self.q - 1.0) * diff)


class BarronLoss(nn.Module):
    """Barron's general adaptive robust loss (CVPR 2019, arXiv:1701.03077).

    A single learnable parameter alpha interpolates between L2 (alpha=2),
    Charbonnier/pseudo-Huber (alpha=1), Cauchy (alpha=0, via the log form) and
    Welsch (alpha=-inf). Learned during training, so no manual beta tuning: the
    network decides how robust it needs to be. Elementwise output.
    """

    def __init__(self, alpha=1.0, learnable=True, scale=1.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha)), requires_grad=learnable)
        self.scale = scale

    def forward(self, pred, target):
        alpha = self.alpha.clamp(min=-8.0, max=2.0)
        x = (pred - target) / self.scale
        x2 = x ** 2

        # Barron's piecewise form has removable singularities at alpha = 0 and 2,
        # so both are evaluated separately and the general branch is only used
        # where it is numerically safe.
        near_two = (alpha - 2.0).abs() < 1e-3
        near_zero = alpha.abs() < 1e-3

        l2_term = 0.5 * x2                                   # alpha == 2
        log_term = torch.log(0.5 * x2 + 1.0)                 # alpha == 0
        a2 = torch.where(near_two, torch.full_like(alpha, -1.0), alpha - 2.0)
        a_safe = torch.where(near_zero, torch.full_like(alpha, 1.0), alpha)
        general = (a2.abs() / a_safe) * (((x2 / a2.abs()) + 1.0).pow(a_safe / 2.0) - 1.0)

        return torch.where(near_two, l2_term, torch.where(near_zero, log_term, general))


class OrdinalLoss(nn.Module):
    """CORAL ordinal regression: K-1 shared-projection logits for K ordered bins.

    LAI bins are ordered, which plain cross-entropy ignores. With few regions per
    bin, enforcing the ordering is a much stronger prior than 4 independent logits.
    """

    def __init__(self):
        super().__init__()

    def forward(self, logits, bin_idx, n_bins):
        # logits: (B, n_bins-1) cumulative logits; target: 1 if bin > k
        targets = torch.zeros_like(logits)
        for k in range(n_bins - 1):
            targets[:, k] = (bin_idx > k).float()
        return nn.functional.binary_cross_entropy_with_logits(logits, targets)


@torch.no_grad()
def predict_loader(model, loader, device, use_amp, tta_modes=(0,), inverse=None):
    model.eval()
    rows = []
    total_loss = 0.0
    criterion = nn.MSELoss(reduction="sum")
    for batch in loader:
        views = batch["views"].to(device, non_blocking=True)
        target = batch["lai"].to(device, non_blocking=True)
        prior = batch["prior"].to(device, non_blocking=True) if model.prior_branch is not None else None
        preds = []
        sigmas = []
        for mode in tta_modes:
            with torch.cuda.amp.autocast(enabled=use_amp):
                main, _, weights, _, log_var = model(apply_tta(views, mode), prior)
            preds.append(main.float())
            if log_var is not None:
                sigmas.append(torch.exp(0.5 * log_var.float()))
            if mode == 0:
                first_weights = weights.float().cpu().numpy()
        pred = torch.stack(preds, dim=0).mean(dim=0)
        if sigmas:
            # averaging TTA views shrinks the predictive variance by roughly 1/m, so
            # combine the per-view sigmas in quadrature-by-count instead of averaging
            sigma = (torch.stack(sigmas, dim=0) ** 2).mean(dim=0).sqrt()
        else:
            sigma = None
        if inverse is not None:
            pred = inverse(pred)
        total_loss += float(criterion(pred, target).item())
        sigma_list = sigma.cpu().tolist() if sigma is not None else [None] * len(target)
        for i, (sample_id, group, location, y, p, s) in enumerate(
            zip(batch["sample_id"], batch["group"], batch["location"],
                target.cpu().tolist(), pred.cpu().tolist(), sigma_list)
        ):
            row = {
                "sample_id": sample_id,
                "group": group,
                "location": location,
                "LAI": y,
                "pred": p,
            }
            if s is not None:
                row["sigma"] = float(s)
            for v in range(first_weights.shape[1]):
                row["w%d" % (v + 1)] = float(first_weights[i, v])
            rows.append(row)
    frame = pd.DataFrame(rows)
    metrics = compute_metrics(frame["LAI"].to_numpy(), frame["pred"].to_numpy())
    metrics["mse_loss"] = total_loss / max(len(frame), 1)
    return frame, metrics


def save_plots(frame, history, out_dir, title, filename="test_scatter.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(frame["LAI"], frame["pred"], s=18, alpha=0.75)
    lo = float(min(frame["LAI"].min(), frame["pred"].min()))
    hi = float(max(frame["LAI"].max(), frame["pred"].max()))
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
    ax.set_xlabel("Measured LAI")
    ax.set_ylabel("Predicted LAI")
    ax.set_title(title)
    m = compute_metrics(frame["LAI"].to_numpy(), frame["pred"].to_numpy())
    ax.text(0.05, 0.92, "R2=%.3f\nRMSE=%.3f" % (m["R2"], m["RMSE"]), transform=ax.transAxes, va="top")
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=160)
    plt.close(fig)

    hist = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(hist["epoch"], hist["train_loss"], label="train")
    axes[0].plot(hist["epoch"], hist["val_mse"], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_title("loss (MSE)")
    axes[0].legend()
    axes[1].plot(hist["epoch"], hist["val_rmse"], label="val RMSE")
    if "val_rmse_smooth" in hist:
        axes[1].plot(hist["epoch"], hist["val_rmse_smooth"], label="val RMSE (smoothed)")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val RMSE")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curve.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train a four-view LAI regressor")
    parser.add_argument("--config", default=None, help="optional json config overriding defaults")
    parser.add_argument("--split-dir", default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-tta", action="store_true", help="evaluate without test-time augmentation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    for key in ("split_dir", "image_size", "batch_size", "epochs", "patience", "num_workers", "seed", "run_name"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    if args.no_tta:
        cfg["tta"] = False

    set_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = cfg["cudnn_benchmark"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and cfg["amp"]

    split_dir = Path(cfg["split_dir"])
    run_name = cfg["run_name"] or time.strftime("%Y%m%d_%H%M%S") + "_" + cfg["arch"] + "_4view"
    out_dir = RUNS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)

    train_set, train_loader = build_loader(split_dir / "train.csv", cfg, train=True)
    val_set, val_loader = build_loader(split_dir / "val.csv", cfg, train=False)
    test_set, test_loader = build_loader(split_dir / "test.csv", cfg, train=False)
    prior_dim = train_set.prior_dim
    print("device=%s amp=%s tta=%s aux_weight=%.2f aug=%s pool=%s ms=%s prior=%s stride=%s resample=%s mixup=%.2f"
          % (device, use_amp, cfg["tta"], cfg["aux_weight"], cfg["aug_mode"], cfg["pool"],
             ("%dx%.2f" % (cfg["image_size"], cfg["small_scale"])) if cfg["multi_scale"] else "off",
             prior_dim if prior_dim else "off",
             (cfg["pool_stride"] * 2 * 2 * cfg["last_stride"]),
             cfg.get("resample", "bilinear"),
             cfg.get("mixup_alpha", 0.0)))
    print("regions: train=%d val=%d test=%d" % (len(train_set), len(val_set), len(test_set)))

    model = MultiViewRegressor(
        arch=cfg["arch"],
        pretrained=cfg["pretrained"],
        n_views=4,
        dropout=cfg["dropout"],
        hidden_dim=cfg["hidden_dim"],
        attn_dim=cfg["attn_dim"],
        aux_head=cfg["aux_head"],
        pool=cfg["pool"],
        gate_hidden=cfg["gate_hidden"],
        multi_scale=cfg["multi_scale"],
        small_scale=cfg["small_scale"],
        prior_dim=prior_dim,
        prior_hidden=cfg["prior_hidden"],
        prior_out=cfg["prior_out"],
        pool_stride=cfg["pool_stride"],
        last_stride=cfg["last_stride"],
        dino_dense=cfg["dino_dense"],
        unfreeze_blocks=cfg["unfreeze_blocks"],
        n_bins=cfg["n_bins"],
        drop_path_rate=cfg["drop_path_rate"],
        trainable_stages=cfg["trainable_stages"],
        spatial_attn=cfg["spatial_attn"],
        pool_mode=cfg["pool_mode"],
        gem_p=cfg["gem_p"],
        coverage_pool=cfg["coverage_pool"],
        grad_checkpoint=cfg["grad_checkpoint"],
        mil_dim=cfg["mil_dim"],
        norm=cfg["norm"],
        freq_dim=cfg["freq_dim"],
        bilinear_dim=cfg["bilinear_dim"],
        bilinear_out=cfg["bilinear_out"],
        fpn_dim=cfg["fpn_dim"],
        deform_refine=cfg["deform_refine"],
        pretrained_path=cfg["pretrained_path"],
        var_head=cfg["var_head"],
        ct_enabled=cfg["ct_enabled"],
        ct_dim=cfg["ct_dim"],
        ct_layers=cfg["ct_layers"],
        ct_heads=cfg["ct_heads"],
        ct_grid=cfg["ct_grid"],
        ct_pool=cfg["ct_pool"],
    ).to(device)

    head_ids = {id(p) for p in list(model.head.parameters())}
    if model.attn is not None:
        head_ids |= {id(p) for p in model.attn.parameters()}
    if model.aux_head is not None:
        head_ids |= {id(p) for p in model.aux_head.parameters()}
    if model.prior_branch is not None:
        head_ids |= {id(p) for p in model.prior_branch.parameters()}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) in head_ids]
    groups = [{"params": head_params, "lr": cfg["head_lr"]}]
    if backbone_params:
        groups.insert(0, {"params": backbone_params, "lr": cfg["backbone_lr"]})
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print("trainable params: %.2fM / %.2fM (frozen backbone: %s)"
          % (n_train / 1e6, n_total / 1e6, "yes" if not backbone_params else "no"))
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)
    if cfg["loss"] in ("mse", "gauss_nll"):
        # gauss_nll reuses the plain squared-error term but replaces it with the
        # Gaussian NLL when the model has a variance head (see the training loop)
        criterion = nn.MSELoss(reduction="none")
    elif cfg["loss"] == "smoothl1":
        criterion = nn.SmoothL1Loss(beta=cfg["smoothl1_beta"], reduction="none")
    elif cfg["loss"] == "quantile":
        criterion = QuantileLoss(cfg["quantile"])
    elif cfg["loss"] == "barron":
        criterion = BarronLoss(cfg["barron_alpha"])
    else:
        raise ValueError("unknown loss: %s" % cfg["loss"])
    forward_t, inverse_t = make_target_transform(cfg["target_transform"])
    ordinal_criterion = OrdinalLoss()
    print("loss=%s target_transform=%s cls=%s/%s vcons=%.2f"
          % (cfg["loss"], cfg["target_transform"], cfg["cls_loss"], cfg["cls_weight"],
             cfg["view_consistency"]))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # ---- class-balanced loss weighting -----------------------------------------
    # The label distribution is strongly centre-heavy (mean 2.68, sd 1.11), which is
    # what makes the model shrink towards the middle. "bin_weight=balanced" gives
    # each LAI bin equal total weight, so the sparse low/high tails are no longer
    # drowned out by the 2-4 range. Weights are derived from the batch targets
    # themselves, so they stay correct under shuffling.
    bin_edges = torch.tensor([0.0, 1.5, 2.5, 3.5, 6.0], device=device)
    mixup_alpha = float(cfg.get("mixup_alpha", 0.0))
    weight_lut = None
    lds_grid = None
    lds_density = None
    if cfg["bin_weight"] == "balanced":
        train_labels = np.asarray(train_set.labels(), dtype=np.float32)
        bin_idx = np.clip(np.digitize(train_labels, [1.5, 2.5, 3.5]), 0, 3)
        counts = np.bincount(bin_idx, minlength=4).astype(np.float64)
        counts[counts == 0] = 1.0
        w = len(train_labels) / (4.0 * counts)
        print("bin counts %s -> weights %s"
              % (counts.astype(int).tolist(), np.round(w, 3).tolist()))
        weight_lut = torch.tensor(w, dtype=torch.float32, device=device)
    elif cfg["bin_weight"] == "lds":
        # Label Distribution Smoothing (Yang et al., ICML 2021, arXiv:2102.09554):
        # the empirical label density is smoothed with a Gaussian kernel before
        # using its inverse as the sample weight, which avoids the hard bucket
        # edges of the "balanced" option.
        train_labels = np.asarray(train_set.labels(), dtype=np.float64)
        grid = np.linspace(float(train_labels.min()), float(train_labels.max()), 512)
        sigma = cfg["lds_sigma"]
        density = np.zeros_like(grid)
        for value in train_labels:
            density += np.exp(-0.5 * ((grid - value) / sigma) ** 2)
        density = density / (density.sum() * (grid[1] - grid[0]))
        inverse = 1.0 / np.maximum(density, density.max() * 1e-3)
        inverse = inverse / inverse.mean()
        lds_grid = torch.tensor(grid, dtype=torch.float32, device=device)
        lds_density = torch.tensor(inverse, dtype=torch.float32, device=device)
        print("LDS: sigma=%.2f  weight range %.2f-%.2f"
              % (sigma, inverse.min(), inverse.max()))
    elif cfg["bin_weight"] != "none":
        raise ValueError("unknown bin_weight: %s" % cfg["bin_weight"])

    # ---- stochastic weight averaging ------------------------------------------
    swa_states = []
    if cfg["swa_start"] > 0:
        print("SWA: averaging weights from epoch %d" % cfg["swa_start"])

    history = []
    rmse_window = []
    best_score = float("inf")
    best_epoch = -1
    bad_epochs = 0
    start = time.time()

    # Exponential moving average of the weights. Averages away the last-epoch
    # optimisation noise, which matters here because the reported checkpoint is the
    # end of the cosine schedule (no early-stop cherry-picking).
    ema_decay = float(cfg["ema_decay"])
    ema_state = None
    ema_steps = 0
    if ema_decay > 0:
        # Average the learnable parameters only. Buffers (BatchNorm running stats,
        # num_batches_tracked) must NOT be averaged across a moving trajectory; they
        # are re-estimated from the data after loading, exactly like the SWA path.
        ema_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()
                     if v.dtype.is_floating_point and k in dict(model.named_parameters())}

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running = 0.0
        seen = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            views = batch["views"].to(device, non_blocking=True)
            target = batch["lai"].to(device, non_blocking=True)
            if mixup_alpha > 0.0:
                # Region-level mixup: blend two quadrats' four views and their LAI.
                # A partly-blended canopy is a physically plausible image, and the
                # smoothed decision surface is what reduces prediction variance -
                # the quantity that drives the ~12% output compression.
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(views.size(0), device=views.device)
                views = lam * views + (1.0 - lam) * views[perm]
                target = lam * target + (1.0 - lam) * target[perm]
            with torch.cuda.amp.autocast(enabled=use_amp):
                main, aux, _, logits, log_var = model(
                    views,
                    batch["prior"].to(device, non_blocking=True) if model.prior_branch is not None else None,
                )
                if log_var is not None:
                    # heteroscedastic Gaussian NLL: the model predicts a per-region
                    # log-variance, so residuals on noisy labels are down-weighted
                    # automatically instead of being fitted as signal
                    lv = log_var.clamp(-8.0, 4.0)
                    per_sample = 0.5 * (torch.exp(-lv) * (main - forward_t(target)) ** 2 + lv)
                else:
                    per_sample = criterion(main, forward_t(target))
                if weight_lut is not None:
                    batch_w = weight_lut[
                        torch.bucketize(target.detach(), bin_edges[1:-1]).clamp(0, 3)]
                    per_sample = per_sample * batch_w
                elif lds_grid is not None:
                    idx = torch.bucketize(target.detach().clamp(
                        min=float(lds_grid[0]), max=float(lds_grid[-1])), lds_grid)
                    idx = idx.clamp(0, len(lds_grid) - 1)
                    per_sample = per_sample * lds_density[idx]
                elif cfg.get("label_weight") == "invvar":
                    # weighted least squares: optimal weights are 1/Var(label error),
                    # and the label error here is the SEM of the SunScan mean
                    per_sample = per_sample * batch["label_weight"].to(device, non_blocking=True)
                loss = per_sample.mean()
                if log_var is not None and cfg.get("sem_supervision", 0.0) > 0:
                    # supervise the uncertainty head with the *measured* label SEM,
                    # so sigma tracks real repeat-measurement noise, not just the
                    # idiosyncrasy of the training residuals
                    sem = batch["sem"].to(device, non_blocking=True).clamp(min=1e-3)
                    loss = loss + cfg["sem_supervision"] * (
                        (lv - torch.log(sem ** 2)) ** 2).mean()
                if aux is not None and cfg["aux_weight"] > 0:
                    aux_target = forward_t(target).unsqueeze(1).expand_as(aux)
                    loss = loss + cfg["aux_weight"] * criterion(aux, aux_target).mean()
                if logits is not None and cfg["cls_weight"] > 0:
                    bin_idx = torch.bucketize(target.detach(), bin_edges[1:-1])
                    bin_idx = bin_idx.clamp(0, model.n_bins - 1)
                    if cfg["cls_loss"] == "ordinal":
                        loss = loss + cfg["cls_weight"] * ordinal_criterion(
                            logits, bin_idx, model.n_bins)
                    else:
                        loss = loss + cfg["cls_weight"] * nn.functional.cross_entropy(
                            logits, bin_idx)
                if aux is not None and cfg["view_consistency"] > 0:
                    # the four views look at the same quadrat, so their per-view
                    # predictions should agree; penalising their spread suppresses
                    # view-specific noise without adding any parameters
                    loss = loss + cfg["view_consistency"] * aux.var(dim=1).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if ema_state is not None:
                ema_steps += 1
                with torch.no_grad():
                    live = dict(model.named_parameters())
                    for key, value in ema_state.items():
                        value.mul_(ema_decay).add_(live[key].detach().float(), alpha=1.0 - ema_decay)
            running += float(loss.item()) * len(target)
            seen += len(target)
        train_loss = running / max(seen, 1)

        _, val_metrics = predict_loader(model, val_loader, device, use_amp, tta_modes=(0,), inverse=inverse_t)
        scheduler.step()

        rmse_window.append(val_metrics["RMSE"])
        window = min(cfg["val_smooth"], len(rmse_window))
        smoothed = float(np.mean(rmse_window[-window:]))

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mse": val_metrics["mse_loss"],
                "val_rmse": val_metrics["RMSE"],
                "val_rmse_smooth": smoothed,
                "val_mae": val_metrics["MAE"],
                "val_r2": val_metrics["R2"],
                "lr_backbone": cfg["backbone_lr"] if backbone_params else 0.0,
            }
        )

        improved = smoothed < best_score - 1e-6
        if improved:
            best_score = smoothed
            best_epoch = epoch
            bad_epochs = 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "smoothed_val_rmse": smoothed},
                       out_dir / "best.pt")
        else:
            bad_epochs += 1

        print(
            "epoch %03d | train %.4f | val rmse %.4f (smooth %.4f) r2 %.3f | best %.4f@%d%s"
            % (epoch, train_loss, val_metrics["RMSE"], smoothed, val_metrics["R2"], best_score, best_epoch,
               " *" if improved else "")
        )
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False, encoding="utf-8-sig")
        if cfg["swa_start"] > 0 and epoch >= cfg["swa_start"]:
            swa_states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        if bad_epochs >= cfg["patience"]:
            print("early stopping at epoch %d" % epoch)
            break

    elapsed = time.time() - start
    torch.save({"state_dict": model.state_dict(), "epoch": len(history)}, out_dir / "last.pt")

    if cfg["swa_start"] > 0 and len(swa_states) > 1:
        # average the collected weights, then re-estimate BatchNorm statistics with a
        # forward pass over the training set (standard SWA procedure)
        avg = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in swa_states[0].items()}
        for state in swa_states:
            for k, v in state.items():
                if v.dtype.is_floating_point:
                    avg[k] += v.float()
                else:
                    avg[k] = v
        for k in avg:
            if avg[k].dtype.is_floating_point:
                avg[k] /= float(len(swa_states))
        model.load_state_dict(avg)
        model.train()
        with torch.no_grad():
            for batch in train_loader:
                model(batch["views"].to(device, non_blocking=True), None)
        model.eval()
        torch.save({"state_dict": model.state_dict(), "epoch": len(history),
                    "swa_n": len(swa_states)}, out_dir / "swa.pt")
        print("SWA: saved averaged weights over %d epochs -> swa.pt" % len(swa_states))

    if ema_state is not None:
        # Debias once at the end (not per step, which would corrupt the recursion).
        debias = 1.0 - ema_decay ** max(ema_steps, 1)
        ema_model = {k: v.clone() for k, v in model.state_dict().items()}
        for key, value in ema_state.items():
            ema_model[key] = (value / debias).to(ema_model[key].dtype)
        # BatchNorm buffers cannot be averaged along the trajectory; reload them from
        # the live model and re-estimate with a forward pass over the training set.
        model.load_state_dict(ema_model)
        model.train()
        with torch.no_grad():
            for batch in train_loader:
                model(batch["views"].to(device, non_blocking=True), None)
        model.eval()
        torch.save({"state_dict": model.state_dict(), "epoch": len(history),
                    "ema_decay": ema_decay, "ema_steps": ema_steps}, out_dir / "ema.pt")
        print("EMA: saved decay=%.4f steps=%d (BN re-estimated) -> ema.pt" % (ema_decay, ema_steps))

    tta_modes = tuple(TTA_MODES.keys()) if cfg["tta"] else (0,)
    results = {
        "run_name": run_name,
        "best_epoch": int(best_epoch),
        "elapsed_sec": round(elapsed, 1),
        "tta_modes": [TTA_MODES[m] for m in tta_modes],
    }

    ckpt_names = ["best", "last"] + (["ema"] if ema_state is not None else [])
    for ckpt_name in ckpt_names:
        ckpt = torch.load(out_dir / ("%s.pt" % ckpt_name), map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        block = {"epoch": int(ckpt["epoch"])}
        for name, loader in (("val", val_loader), ("test", test_loader)):
            frame, metrics = predict_loader(model, loader, device, use_amp, tta_modes=tta_modes, inverse=inverse_t)
            frame = frame.sort_values("sample_id")
            frame.to_csv(out_dir / ("%s_%s_predictions.csv" % (ckpt_name, name)), index=False,
                         encoding="utf-8-sig")
            metrics["per_location"] = {
                loc: compute_metrics(sub["LAI"].to_numpy(), sub["pred"].to_numpy())
                for loc, sub in frame.groupby("location")
            }
            block[name] = metrics
            if name == "test":
                save_plots(frame, history, out_dir, "Test set (%s, TTA=%s)" % (ckpt_name, cfg["tta"]),
                           filename="test_scatter_%s.png" % ckpt_name)
                frame.to_csv(out_dir / "predictions_test.csv", index=False, encoding="utf-8-sig")
        results[ckpt_name] = block

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    print("\n=== %s (TTA=%s) ===" % (run_name, cfg["tta"]))
    for ckpt_name in ckpt_names:
        for split in ("val", "test"):
            m = results[ckpt_name][split]
            print(
                "%-4s/%-4s (ep %2d): n=%d R2=%.4f RMSE=%.4f MAE=%.4f rRMSE=%.2f%% r=%.4f bias=%+.4f"
                % (ckpt_name, split, results[ckpt_name]["epoch"], m["n"], m["R2"], m["RMSE"], m["MAE"],
                   m["rRMSE_pct"], m["pearson_r"], m["bias"])
            )
    print("outputs: %s" % out_dir)


if __name__ == "__main__":
    main()
