"""Figures for the backbone-comparison section of the summary document."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import PROJECT_ROOT, RUNS_DIR

FIG_DIR = PROJECT_ROOT / "docs" / "figures"

# label, family, input size, params (M), list of runs (1 or 3 seeds)
BACKBONES = [
    ("ResNet18", "ResNet", 384, 11.2, ["v6_box_resample", "v7_box_seed43", "v7_box_seed44"]),
    ("ResNet34", "ResNet", 384, 21.5, ["v9_resnet34"]),
    ("MobileNetV3-L", "MobileNet", 384, 4.7, ["v9_mnv3", "v9_mnv3_seed43", "v9_mnv3_seed44"]),
    ("EfficientNet-B0", "EfficientNet", 384, 4.5, ["v9_effb0"]),
    ("EfficientNet-B2", "EfficientNet", 384, 8.2,
     ["v9_effb2", "v9_effb2_seed43", "v9_effb2_seed44"]),
    ("DenseNet-121", "DenseNet", 384, 7.4, ["v9_densenet121"]),
    ("DINOv2-S/14", "ViT", 392, 21.5, ["v8_dino_ftall", "v9_dino_lr1", "v9_dino_lr3"]),
    ("LeViT-256 (224)", "ViT-hybrid", 224, 18.1, ["v9_levit224_fp32"]),
    ("ResNet18 (224)", "ResNet", 224, 11.4, ["v9_resnet18_224"]),
]

FAMILY_COLOR = {
    "ResNet": "#1f77b4",
    "MobileNet": "#2ca02c",
    "EfficientNet": "#9467bd",
    "DenseNet": "#8c564b",
    "ViT": "#d62728",
    "ViT-hybrid": "#ff7f0e",
}


def last_test(run):
    with open(RUNS_DIR / run / "metrics.json", "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    block = data.get("last") or data.get("best") or data
    return block["test"]


def fig_params_vs_r2():
    rows = []
    for label, family, size, params, runs in BACKBONES:
        values = np.array([last_test(r)["R2"] for r in runs])
        rows.append((label, family, size, params, values.mean(),
                     values.std(ddof=1) if len(values) > 1 else 0.0, len(values)))

    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    seen = set()
    for label, family, size, params, r2, sd, n in rows:
        marker = "o" if size == 384 else "s"
        legend_label = family if family not in seen else None
        seen.add(family)
        ax.errorbar(params, r2, yerr=sd if n > 1 else None, fmt=marker, markersize=9,
                    color=FAMILY_COLOR[family], markeredgecolor="white", markeredgewidth=0.8,
                    capsize=4 if n > 1 else 0, elinewidth=1.2, zorder=3, label=legend_label)
        ax.annotate("%s\n(@%d, n=%d)" % (label, size, n), (params, r2), fontsize=7.5,
                    xytext=(9, -8), textcoords="offset points")

    best = max(rows, key=lambda r: r[4] if r[2] == 384 else -1)
    ax.axhline(best[4], color="k", linestyle="--", linewidth=1.1,
               label="best @384: %s, R2=%.4f" % (best[0], best[4]))
    ax.set_xlabel("trainable parameters (millions)")
    ax.set_ylabel("test R2 (last checkpoint, TTA x6)")
    ax.set_title("Parameter count vs accuracy: 4-11M is the sweet spot, 21M is clearly worse\n"
                 "(error bars = +-1 SD over seeds where replicated)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sum6_backbone_params.png", dpi=170)
    plt.close(fig)


def fig_resolution_sweep():
    """ResNet18 R2 vs input resolution, all other settings fixed."""
    points = [(224, "v9_resnet18_224"), (320, "ablate_320_single"),
              (384, "v6_box_resample"), (512, "ablate_512_single")]
    xs, ys, labels = [], [], []
    for size, run in points:
        metrics = last_test(run)
        xs.append(size)
        ys.append(metrics["R2"])
        labels.append("%.4f" % metrics["R2"])

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(xs, ys, "o-", color="#1f77b4", linewidth=1.6, markersize=7)
    for x, y, text in zip(xs, ys, labels):
        ax.annotate(text, (x, y), fontsize=8, xytext=(0, 9), textcoords="offset points",
                    ha="center")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlim(180, 560)
    ax.set_xlabel("input resolution (px)")
    ax.set_ylabel("test R2 (last checkpoint)")
    ax.set_title("Resolution sweep (ResNet18): 384 is the optimum, inverted-U shape")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sum7_resolution.png", dpi=170)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_params_vs_r2()
    fig_resolution_sweep()
    print("saved: sum6_backbone_params.png, sum7_resolution.png")


if __name__ == "__main__":
    main()
