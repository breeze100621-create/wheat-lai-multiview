"""Figures for the 5-fold OOF section."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PROJECT_ROOT, RUNS_DIR
from metrics import compute_metrics

FIG_DIR = PROJECT_ROOT / "docs" / "figures"
MODELS = [("cv_effb2", "EfficientNet-B2 (8.2M)", "#9467bd"),
          ("cv_resnet18", "ResNet18 (11.2M)", "#1f77b4")]


def load_oof(name):
    frame = pd.read_csv(RUNS_DIR / name / "oof_predictions.csv", encoding="utf-8-sig")
    return frame.set_index("sample_id").sort_index()


def fig_fold_bars():
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    width = 0.36
    x = np.arange(1, 6)
    for i, (name, label, color) in enumerate(MODELS):
        with open(RUNS_DIR / name / "metrics_oof.json", "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        values = [data["per_fold"][str(k)]["R2"] for k in range(1, 6)]
        ax.bar(x + (i - 0.5) * width, values, width, label=label, color=color, alpha=0.85)
    ax.axhline(0.90, color="k", linestyle="--", linewidth=1, label="single-split reference 0.90")
    ax.set_xticks(x)
    ax.set_xticklabels(["fold %d" % k for k in x])
    ax.set_ylim(0.82, 0.92)
    ax.set_ylabel("test R2 (last checkpoint, TTA x6)")
    ax.set_title("5-fold CV: per-fold R2 (each fold = 48-49 held-out regions)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sum8_cv_folds.png", dpi=170)
    plt.close(fig)


def fig_oof_scatter():
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.6), sharex=True, sharey=True)
    for ax, (name, label, color) in zip(axes, MODELS):
        frame = load_oof(name)
        al = frame[frame["location"] == "AL"]
        yd = frame[frame["location"] == "YD"]
        ax.scatter(al["LAI"], al["pred"], s=16, alpha=0.75, color=color, label="Anling (n=%d)" % len(al))
        ax.scatter(yd["LAI"], yd["pred"], s=16, alpha=0.75, color="#ff7f0e", marker="^",
                   label="Yangduo (n=%d)" % len(yd))
        lo, hi = 0.3, 5.8
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        m = compute_metrics(frame["LAI"].to_numpy(), frame["pred"].to_numpy())
        al_r2 = compute_metrics(al["LAI"].to_numpy(), al["pred"].to_numpy())["R2"]
        yd_r2 = compute_metrics(yd["LAI"].to_numpy(), yd["pred"].to_numpy())["R2"]
        ax.set_title("%s\nOOF R2=%.4f  (AL %.3f / YD %.3f)" % (label, m["R2"], al_r2, yd_r2), fontsize=9)
        ax.set_xlabel("measured LAI")
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("predicted LAI")
    fig.suptitle("Out-of-fold predictions, all 243 regions", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "sum9_cv_oof_scatter.png", dpi=170)
    plt.close(fig)


def fig_dual_weight():
    a = load_oof("cv_effb2")
    b = load_oof("cv_resnet18")
    weights = np.round(np.arange(0, 1.001, 0.05), 2)
    r2, al, yd = [], [], []
    for w in weights:
        pred = w * a["pred"].to_numpy() + (1 - w) * b["pred"].to_numpy()
        r2.append(compute_metrics(a["LAI"].to_numpy(), pred)["R2"])
        mask_al = (a["location"] == "AL").to_numpy()
        al.append(compute_metrics(a["LAI"].to_numpy()[mask_al], pred[mask_al])["R2"])
        yd.append(compute_metrics(a["LAI"].to_numpy()[~mask_al], pred[~mask_al])["R2"])

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(weights, r2, "o-", color="#2ca02c", markersize=4, label="all 243 regions")
    ax.plot(weights, al, "s--", color="#1f77b4", markersize=3.5, label="Anling (dense)")
    ax.plot(weights, yd, "^--", color="#ff7f0e", markersize=3.5, label="Yangduo (sparse)")
    best_i = int(np.argmax(r2))
    ax.axvline(weights[best_i], color="k", linestyle=":", linewidth=1)
    ax.annotate("best R2=%.4f at w=%.2f" % (r2[best_i], weights[best_i]),
                (weights[best_i], r2[best_i]), xytext=(-150, 18), textcoords="offset points",
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("mixing weight w  (w x EfficientNet-B2 + (1-w) x ResNet18)")
    ax.set_ylabel("OOF R2")
    ax.set_title("Two-backbone joint prediction on the 243-region OOF set")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sum10_dual_weight.png", dpi=170)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_fold_bars()
    fig_oof_scatter()
    fig_dual_weight()
    print("saved: sum8_cv_folds.png, sum9_cv_oof_scatter.png, sum10_dual_weight.png")


if __name__ == "__main__":
    main()
