"""Generate the figures used by docs/模型优化工作总结.md.

All numbers come from runs/*/metrics.json and runs/*/*_predictions.csv, so the
figures stay consistent with the tables in the summary document.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import PROJECT_ROOT, RUNS_DIR

FIG_DIR = PROJECT_ROOT / "docs" / "figures"
ANNOT_DIR = PROJECT_ROOT / "docs" / "figures"

# run name -> (display label, group)
RUN_TABLE = [
    ("basic_resnet18_4view_seed42", "v1 baseline", "v1"),
    ("basic_resnet18_4view_bs12", "v1 baseline bs12", "v1"),
    ("ablate_v1config_schedule", "v1 arch + new schedule", "v1"),
    ("ablate_noaug", "no augmentation", "ablation"),
    ("ablate_concat", "concat pooling", "ablation"),
    ("ablate_noaux", "no aux head", "ablation"),
    ("ablate_rrc", "RRC augmentation", "ablation"),
    ("v2_attn_aux_tta", "v2 seed42", "v2"),
    ("v2_seed43", "v2 seed43", "v2"),
    ("v2_seed44", "v2 seed44", "v2"),
    ("ablate_512_single", "512 single", "resolution"),
    ("ablate_320_single", "320 single", "resolution"),
    ("v3_ms512_384_seed42", "512+384 multi-scale", "failed"),
    ("v3_prior_seed42", "colour/texture branch", "failed"),
    ("v3_reg_seed42", "stronger reg (early-stop)", "failed"),
    ("v5_log_seed42", "log target", "failed"),
    ("v5_quantile_seed42", "quantile loss", "failed"),
    ("v4_base_seed42", "v4 baseline (60ep)", "v4"),
    ("v4_reg_seed42", "v4 stronger reg", "v4"),
    ("v6_coarse_stride64", "stride 64 (coarse)", "granularity"),
    ("v6_fine_stride16", "stride 16 (fine)", "granularity"),
    ("v6_box_resample", "area resample s42", "granularity"),
    ("v7_box_seed43", "area resample s43", "granularity"),
    ("v7_box_seed44", "area resample s44", "granularity"),
    ("v7_boxfine_seed42", "area + stride16", "granularity"),
]

GROUP_COLOR = {
    "v1": "#8c8c8c",
    "ablation": "#b0b0b0",
    "v2": "#1f77b4",
    "resolution": "#9467bd",
    "failed": "#d62728",
    "v4": "#2ca02c",
    "granularity": "#ff7f0e",
}

BASELINE_MEAN = 0.8998
BASELINE_SD = 0.0103


def load_metrics(name):
    with open(RUNS_DIR / name / "metrics.json", "r", encoding="utf-8-sig") as fh:
        return json.load(fh)


def last_test(name):
    data = load_metrics(name)
    block = data.get("last") or data.get("best") or data
    return block["test"]


def fig_all_runs():
    rows = []
    for name, label, group in RUN_TABLE:
        metrics = last_test(name)
        rows.append((label, group, metrics["R2"], metrics["per_location"]["AL"]["R2"],
                     metrics["per_location"]["YD"]["R2"]))
    frame = pd.DataFrame(rows, columns=["label", "group", "R2", "AL", "YD"])
    frame = frame.sort_values("R2")

    fig, ax = plt.subplots(figsize=(9.5, 7.4))
    colors = [GROUP_COLOR[g] for g in frame["group"]]
    bars = ax.barh(frame["label"], frame["R2"], color=colors, height=0.72)
    ax.axvline(BASELINE_MEAN, color="k", linestyle="--", linewidth=1.1,
               label="v2 3-seed mean %.4f" % BASELINE_MEAN)
    ax.axvspan(BASELINE_MEAN - BASELINE_SD, BASELINE_MEAN + BASELINE_SD,
               color="k", alpha=0.10, label="+-1 seed SD (%.4f)" % BASELINE_SD)
    for bar, value in zip(bars, frame["R2"]):
        ax.text(value + 0.002, bar.get_y() + bar.get_height() / 2, "%.3f" % value,
                va="center", fontsize=7.5)
    ax.set_xlim(min(frame["R2"]) - 0.03, max(frame["R2"]) + 0.03)
    ax.set_xlabel("test R2 (last checkpoint, TTA x6)")
    ax.set_title("All %d configurations, sorted by test R2" % len(frame))
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sum1_all_runs.png", dpi=170)
    plt.close(fig)
    return frame


def fig_location_tradeoff(frame):
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    for group, sub in frame.groupby("group"):
        ax.scatter(sub["AL"], sub["YD"], s=52, color=GROUP_COLOR[group], label=group, alpha=0.9,
                   edgecolor="white", linewidth=0.6)
    offsets = {
        "v4 stronger reg": (6, -12),
        "stride 16 (fine)": (6, 4),
        "stride 64 (coarse)": (6, -11),
        "area resample s42": (6, 4),
        "area + stride16": (-78, 2),
        "colour/texture branch": (6, 2),
        "v2 seed42": (-6, -12),
        "stronger reg": (8, 6),
    }
    for _, row in frame.iterrows():
        if row["label"] in offsets:
            ax.annotate(row["label"], (row["AL"], row["YD"]), fontsize=7,
                        xytext=offsets[row["label"]], textcoords="offset points")
    ax.set_xlabel("test R2 on Anling (dense canopy, LAI up to 5.66)")
    ax.set_ylabel("test R2 on Yangduo (sparse canopy, LAI 0.38-3.64)")
    ax.set_title("Site trade-off: no configuration wins on both")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sum2_location_tradeoff.png", dpi=170)
    plt.close(fig)


def fig_bins():
    configs = [
        ("v4_base_seed42", "baseline"),
        ("v4_reg_seed42", "stronger reg"),
        ("v6_box_resample", "area resample"),
        ("v6_fine_stride16", "stride16 fine"),
        ("v6_coarse_stride64", "stride64 coarse"),
    ]
    edges = [0, 2, 3, 4, 6]
    labels = ["1-2", "2-3", "3-4", "4-6"]
    table = {}
    counts = None
    for name, label in configs:
        frame = pd.read_csv(RUNS_DIR / name / "last_test_predictions.csv", encoding="utf-8-sig")
        frame["bin"] = pd.cut(frame["LAI"], edges, labels=labels)
        grouped = frame.groupby("bin").apply(lambda g: (g["pred"] - g["LAI"]).mean())
        table[label] = [grouped.get(l, np.nan) for l in labels]
        if counts is None:
            counts = frame.groupby("bin").size()

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(labels))
    width = 0.16
    for i, (label, values) in enumerate(table.items()):
        ax.bar(x + (i - 2) * width, values, width, label=label)
    ax.axhline(0, color="k", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["%s\n(n=%d)" % (l, counts.get(l, 0)) for l in labels])
    ax.set_xlabel("measured LAI bin")
    ax.set_ylabel("mean bias (predicted - measured)")
    ax.set_title("Error structure: low-LAI over-estimation vs high-LAI shrinkage")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sum3_bins.png", dpi=170)
    plt.close(fig)


def fig_train_vs_test():
    train = pd.read_csv(RUNS_DIR / "v4_reg_seed42" / "eval_train_tta.csv", encoding="utf-8-sig")
    test = pd.read_csv(RUNS_DIR / "v4_reg_seed42" / "last_test_predictions.csv", encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.5), sharex=True, sharey=True)
    for ax, frame, title in ((axes[0], train, "train (170 regions)"),
                             (axes[1], test, "test (37 regions)")):
        ax.scatter(frame["LAI"], frame["pred"], s=15, alpha=0.7)
        lo = float(min(frame["LAI"].min(), frame["pred"].min()))
        hi = float(max(frame["LAI"].max(), frame["pred"].max()))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        slope, intercept = np.polyfit(frame["LAI"], frame["pred"], 1)
        xs = np.array([lo, hi])
        ax.plot(xs, slope * xs + intercept, color="tab:red", linewidth=1.4,
                label="fit slope %.3f" % slope)
        r2 = 1 - ((frame["LAI"] - frame["pred"]) ** 2).sum() / ((frame["LAI"] - frame["LAI"].mean()) ** 2).sum()
        ax.set_title("%s  R2=%.4f" % (title, r2))
        ax.set_xlabel("measured LAI")
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("predicted LAI")
    fig.suptitle("Shrinkage is a generalisation effect, not a loss-function artefact", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "sum4_train_vs_test.png", dpi=170)
    plt.close(fig)


def fig_seed_repeat():
    base = [("v2_attn_aux_tta", "s42"), ("v2_seed43", "s43"), ("v2_seed44", "s44")]
    box = [("v6_box_resample", "s42"), ("v7_box_seed43", "s43"), ("v7_box_seed44", "s44")]
    base_r2 = [last_test(r)["R2"] for r, _ in base]
    box_r2 = [last_test(r)["R2"] for r, _ in box]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    positions = [0, 1]
    data = [base_r2, box_r2]
    parts = ax.boxplot(data, positions=positions, widths=0.42, patch_artist=True,
                       medianprops=dict(color="k"))
    for patch, color in zip(parts["boxes"], ("#1f77b4", "#ff7f0e")):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    for i, values in enumerate(data):
        ax.scatter([positions[i]] * len(values), values, color="k", s=26, zorder=3)
        ax.text(positions[i] + 0.24, np.mean(values), "%.4f +- %.4f" % (np.mean(values), np.std(values, ddof=1)),
                fontsize=8, va="center")
    ax.set_xticks(positions)
    ax.set_xticklabels(["bilinear resampling", "area (BOX) resampling"])
    ax.set_ylabel("test R2 (last checkpoint)")
    ax.set_title("3-seed replication: single-run 0.9110 does not survive")
    ax.grid(axis="y", alpha=0.25)
    ax.set_xlim(-0.6, 1.75)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "sum5_seed_repeat.png", dpi=170)
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    frame = fig_all_runs()
    fig_location_tradeoff(frame)
    fig_bins()
    fig_train_vs_test()
    fig_seed_repeat()
    print("figures written to %s" % FIG_DIR)
    for name in ("sum1_all_runs", "sum2_location_tradeoff", "sum3_bins",
                 "sum4_train_vs_test", "sum5_seed_repeat"):
        print("  %s.png" % name)


if __name__ == "__main__":
    main()
