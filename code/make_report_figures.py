"""Generate all figures used by docs/report.md."""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PROJECT_ROOT, RUNS_DIR

FIG_DIR = PROJECT_ROOT / "docs" / "figures"

SEED_RUNS = ["v2_attn_aux_tta", "v2_seed43", "v2_seed44"]
SEED_LABELS = {"v2_attn_aux_tta": "seed 42", "v2_seed43": "seed 43", "v2_seed44": "seed 44"}

ABLATIONS = [
    ("v2_attn_aux_tta", "Full model"),
    ("ablate_rrc", "Aug: RandomResizedCrop"),
    ("ablate_noaug", "No augmentation"),
    ("ablate_concat", "Concat pooling"),
    ("ablate_noaux", "No auxiliary head"),
    ("ablate_v1config_schedule", "v1 architecture"),
]

ALL_RUNS = [
    ("basic_resnet18_4view_seed42", "v1 baseline"),
    ("basic_resnet18_4view_bs12", "v1 baseline (bs12)"),
    ("ablate_v1config_schedule", "v1 arch + new schedule"),
    ("ablate_noaug", "no augmentation"),
    ("ablate_concat", "concat pooling"),
    ("ablate_noaux", "no aux head"),
    ("ablate_rrc", "RRC augmentation"),
    ("v2_seed43", "v2 seed 43"),
    ("v2_seed44", "v2 seed 44"),
    ("v2_attn_aux_tta", "v2 seed 42"),
]


def load_metrics(name):
    with open(RUNS_DIR / name / "metrics.json", "r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def load_history(name):
    hist = pd.read_csv(RUNS_DIR / name / "history.csv")
    if "val_rmse_smooth" not in hist.columns:
        hist["val_rmse_smooth"] = hist["val_rmse"].rolling(3, min_periods=1).mean()
    return hist


def load_predictions(name, split, which="best"):
    path = RUNS_DIR / name / ("%s_%s_predictions.csv" % (which, split))
    if not path.exists():
        path = RUNS_DIR / name / ("predictions_%s.csv" % split)
    return pd.read_csv(path)


def test_of(data, which="best"):
    block = data.get(which, data)
    return block.get("test", {}), block


def fig_scatter_grid():
    """Scatter of measured vs predicted for the three v2 seeds (test set)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    for ax, name in zip(axes, SEED_RUNS):
        frame = load_predictions(name, "test")
        data = load_metrics(name)
        test, block = test_of(data)
        ax.scatter(frame["LAI"], frame["pred"], s=32, alpha=0.8, edgecolor="none")
        lo = float(min(frame["LAI"].min(), frame["pred"].min())) - 0.15
        hi = float(max(frame["LAI"].max(), frame["pred"].max())) + 0.15
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, label="1:1")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Measured LAI (SunScan)")
        ax.set_title("%s  (n=%d)" % (SEED_LABELS[name], test["n"]), fontsize=11)
        ax.text(0.04, 0.95,
                "R² = %.3f\nRMSE = %.3f\nMAE = %.3f" % (test["R2"], test["RMSE"], test["MAE"]),
                transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.75", alpha=0.9))
        ax.grid(alpha=0.25, linestyle=":")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Predicted LAI")
    axes[0].legend(loc="lower right", fontsize=9)
    fig.suptitle("Test set predictions — 4-view ResNet18 (37 regions)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_scatter_seeds.png", dpi=200)
    plt.close(fig)


def fig_scatter_v1_vs_v2():
    """Side-by-side: v1 baseline vs v2 full model on the same test set."""
    pairs = [("basic_resnet18_4view_seed42", "v1 baseline"), ("v2_attn_aux_tta", "v2 full model")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    for ax, (name, label) in zip(axes, pairs):
        frame = load_predictions(name, "test")
        test, _ = test_of(load_metrics(name))
        ax.scatter(frame["LAI"], frame["pred"], s=34, alpha=0.8)
        lo, hi = 0.3, 5.8
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Measured LAI")
        ax.set_title(label, fontsize=11)
        ax.text(0.04, 0.95, "R² = %.3f\nRMSE = %.3f" % (test["R2"], test["RMSE"]),
                transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.75", alpha=0.9))
        ax.grid(alpha=0.25, linestyle=":")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Predicted LAI")
    fig.suptitle("Effect of the v2 changes on the same 37 test regions", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_v1_vs_v2.png", dpi=200)
    plt.close(fig)


def fig_training_curve():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    for name in ["basic_resnet18_4view_seed42", "v2_attn_aux_tta", "ablate_noaug"]:
        hist = load_history(name)
        label = {"basic_resnet18_4view_seed42": "v1 baseline",
                 "v2_attn_aux_tta": "v2 full model",
                 "ablate_noaug": "no augmentation"}[name]
        axes[0].plot(hist["epoch"], hist["train_loss"], label=label, lw=1.4)
        axes[1].plot(hist["epoch"], hist["val_rmse_smooth"], label=label, lw=1.4)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("train loss (MSE)")
    axes[0].set_title("Training loss")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.25, linestyle=":")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val RMSE (3-epoch smoothed)")
    axes[1].set_title("Validation error")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.25, linestyle=":")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_training_curves.png", dpi=200)
    plt.close(fig)


def fig_run_comparison():
    rows = []
    for name, label in ALL_RUNS:
        test, _ = test_of(load_metrics(name))
        rows.append({"label": label, "R2": test["R2"], "RMSE": test["RMSE"]})
    df = pd.DataFrame(rows).sort_values("R2")

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    colors = ["#2a7fb8" if "v2" in l or l == "RRC augmentation" else "#9aa7b1" for l in df["label"]]
    colors = ["#c8462f" if l in ("v2 seed 42", "v2 seed 43", "v2 seed 44") else c
              for l, c in zip(df["label"], colors)]
    bars = ax.barh(df["label"], df["R2"], color=colors, height=0.68)
    for bar, value in zip(bars, df["R2"]):
        ax.text(value + 0.006, bar.get_y() + bar.get_height() / 2, "%.3f" % value,
                va="center", fontsize=9)
    ax.axvline(0.93, color="#d08b00", linestyle="--", lw=1.4)
    ax.text(0.932, 0.2, "target 0.93", color="#d08b00", fontsize=9, rotation=90, va="bottom")
    ax.set_xlim(0.70, 0.96)
    ax.set_xlabel("Test R² (37 regions)")
    ax.set_title("All runs, same split", fontsize=12)
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_run_comparison.png", dpi=200)
    plt.close(fig)


def fig_seed_stability():
    data = []
    for name in SEED_RUNS:
        m = load_metrics(name)
        b, _ = test_of(m, "best")
        l, _ = test_of(m, "last")
        data.append({"label": SEED_LABELS[name], "best": b["R2"], "last": l["R2"]})
    df = pd.DataFrame(data)

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(df))
    width = 0.36
    floor = 0.84
    ax.bar(x - width / 2, df["best"] - floor, width, bottom=floor, label="best checkpoint", color="#2a7fb8")
    ax.bar(x + width / 2, df["last"] - floor, width, bottom=floor, label="last checkpoint", color="#8fb8d4")
    mean = df["best"].mean()
    std = df["best"].std(ddof=0)
    ax.axhline(mean, color="#c8462f", lw=1.4, linestyle="-")
    ax.fill_between([-0.6, len(df) - 0.4], mean - std, mean + std, color="#c8462f", alpha=0.13)
    ax.text(len(df) - 0.45, mean + std + 0.006, "mean %.3f ± %.3f" % (mean, std),
            ha="right", fontsize=9, color="#c8462f")
    for i, (b, l) in enumerate(zip(df["best"], df["last"])):
        ax.text(i - width / 2, b + 0.004, "%.3f" % b, ha="center", fontsize=8.5)
        ax.text(i + width / 2, l + 0.004, "%.3f" % l, ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(df["label"])
    ax.set_ylim(0.84, 0.94)
    ax.set_ylabel("Test R²")
    ax.set_title("Seed stability and checkpoint sensitivity", fontsize=12)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_seed_stability.png", dpi=200)
    plt.close(fig)


def fig_ablation():
    rows = []
    full, _ = test_of(load_metrics("v2_attn_aux_tta"))
    for name, label in ABLATIONS:
        test, _ = test_of(load_metrics(name))
        rows.append({"label": label, "R2": test["R2"], "delta": test["R2"] - full["R2"]})
    df = pd.DataFrame(rows).sort_values("R2")

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    colors = ["#2a7fb8" if l == "Full model" else "#b9c3cc" for l in df["label"]]
    bars = ax.barh(df["label"], df["R2"], color=colors, height=0.66)
    for bar, r2, d in zip(bars, df["R2"], df["delta"]):
        txt = "%.3f" % r2 if abs(d) < 1e-9 else "%.3f (%+.3f)" % (r2, d)
        ax.text(r2 + 0.005, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=9)
    ax.set_xlim(0.76, 0.945)
    ax.set_xlabel("Test R² (37 regions, seed 42, with TTA)")
    ax.set_title("Single-factor ablation", fontsize=12)
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.5, 0.012, "seed std = 0.012 → deltas below this are not significant",
             ha="center", fontsize=8.5, color="0.35")
    fig.savefig(FIG_DIR / "fig6_ablation.png", dpi=200)
    plt.close(fig)


def fig_error_by_bin():
    frame = load_predictions("v2_attn_aux_tta", "test")
    edges = [0, 1, 2, 3, 4, 6]
    labels = ["0–1", "1–2", "2–3", "3–4", "4–6"]
    frame["bin"] = pd.cut(frame["LAI"], bins=edges, labels=labels, right=False)
    stats = frame.groupby("bin").apply(
        lambda g: pd.Series({"n": len(g), "bias": (g["pred"] - g["LAI"]).mean(),
                             "rmse": np.sqrt(((g["pred"] - g["LAI"]) ** 2).mean())})
    ).reset_index()
    stats = stats[stats["n"] > 0].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    x = np.arange(len(stats))
    axes[0].bar(x, stats["bias"], color=np.where(stats["bias"] >= 0, "#c8462f", "#2a7fb8"), width=0.6)
    axes[0].axhline(0, color="k", lw=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["%s\n(n=%d)" % (b, n) for b, n in zip(stats["bin"], stats["n"])])
    axes[0].set_xlabel("Measured LAI range")
    axes[0].set_ylabel("mean bias (pred − obs)")
    axes[0].set_title("Bias by LAI range")
    axes[0].grid(axis="y", alpha=0.25, linestyle=":")

    axes[1].bar(x, stats["rmse"], color="#5b8db8", width=0.6)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["%s\n(n=%d)" % (b, n) for b, n in zip(stats["bin"], stats["n"])])
    axes[1].set_xlabel("Measured LAI range")
    axes[1].set_ylabel("RMSE")
    axes[1].set_title("Error magnitude by LAI range")
    axes[1].grid(axis="y", alpha=0.25, linestyle=":")
    fig.suptitle("Error structure of the v2 model (test set)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_error_by_bin.png", dpi=200)
    plt.close(fig)


def fig_location():
    rows = []
    for name in SEED_RUNS:
        test, _ = test_of(load_metrics(name))
        for loc, m in test["per_location"].items():
            rows.append({"seed": SEED_LABELS[name], "location": loc, "R2": m["R2"], "RMSE": m["RMSE"]})
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, metric in zip(axes, ["R2", "RMSE"]):
        pivot = df.pivot(index="seed", columns="location", values=metric)
        pivot.plot(kind="bar", ax=ax, width=0.75,
                   color={"AL": "#2a7fb8", "YD": "#c98a3f"})
        ax.set_title("%s by location" % metric)
        ax.set_xlabel("")
        ax.set_ylabel(metric)
        ax.grid(axis="y", alpha=0.25, linestyle=":")
        ax.legend(title="location", fontsize=9)
        ax.tick_params(axis="x", rotation=0)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=8, padding=1)
    fig.suptitle("Location breakdown (AL n=20, YD n=17)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_by_location.png", dpi=200)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.size"] = 10
    fig_scatter_grid()
    fig_scatter_v1_vs_v2()
    fig_training_curve()
    fig_run_comparison()
    fig_seed_stability()
    fig_ablation()
    fig_error_by_bin()
    fig_location()
    for path in sorted(FIG_DIR.glob("*.png")):
        print("%-34s %6.1f KB" % (path.name, path.stat().st_size / 1024))


if __name__ == "__main__":
    main()
