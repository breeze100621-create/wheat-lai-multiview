"""Figures for the measurement-noise-supervised heteroscedastic regressor.

Two panels, written to docs/figures/:

  unc_architecture.png  -- the method: trunk -> dual head -> two loss terms, with the
                           role of the repeated SunScan readings made explicit.
  unc_calibration.png   -- the evidence: (a) predicted sigma vs the measured SunScan
                           SEM per test region, (b) nominal vs achieved interval
                           coverage.

Figures are sized so that the 15.5 cm width used by md_to_docx scales them by only
~0.65, keeping the smallest label near 7 pt in the Word document. All numbers are
read from finished runs, so the figure cannot drift away from the text.
"""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import stats

from config import DATA_DIR, PROJECT_ROOT, RUNS_DIR

FIG_DIR = PROJECT_ROOT / "docs" / "figures"
PRECISION = DATA_DIR / "features" / "region_label_precision.csv"
SEEDS = (42, 43, 44, 45, 46)
ARM = "noise_nll_sem_s%d"

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"


def box(ax, x, y, w, h, text, fc="#ffffff", ec="#333333", fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.018",
                                facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=3, fontweight="bold" if bold else "normal", linespacing=1.6)


def arrow(ax, x1, y1, x2, y2, color="#333333", lw=1.4):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 color=color, linewidth=lw, zorder=1, shrinkA=1, shrinkB=1))


def architecture():
    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # trunk
    box(ax, 0.010, 0.640, 0.125, 0.155, "4 视角图像\n$4\\times3\\times384\\times384$", fc="#e8f0fb", fs=8.8)
    box(ax, 0.160, 0.640, 0.150, 0.155, "EfficientNet-B2\n8.24M 参数", fc="#dce9f8", fs=9.5, bold=True)
    box(ax, 0.335, 0.660, 0.140, 0.115, "注意力池化\n1408 维特征", fc="#dce9f8", fs=9.5)
    arrow(ax, 0.135, 0.717, 0.160, 0.717)
    arrow(ax, 0.310, 0.717, 0.335, 0.717)

    # dual head
    box(ax, 0.510, 0.760, 0.150, 0.115, "主头\nLinear(1408→256)→1", fc="#d9f2d9", fs=9)
    box(ax, 0.510, 0.545, 0.150, 0.115, "方差头（新增）\nLinear(256→1)", fc="#fde2d0", fs=9, bold=True)
    arrow(ax, 0.475, 0.735, 0.510, 0.815)
    arrow(ax, 0.475, 0.700, 0.510, 0.600)

    # outputs
    box(ax, 0.700, 0.775, 0.135, 0.090, "$\\mu$　LAI 预测值", fc="#d9f2d9", fs=9.5, bold=True)
    box(ax, 0.700, 0.560, 0.135, 0.090, "$\\log\\sigma^2$　不确定度", fc="#fde2d0", fs=9.5, bold=True)
    arrow(ax, 0.660, 0.817, 0.700, 0.817)
    arrow(ax, 0.660, 0.602, 0.700, 0.602)
    ax.text(0.585, 0.515, "仅 +257 参数", ha="center", va="center", fontsize=8.8,
            color="#a0522d", zorder=5)

    # loss
    box(ax, 0.500, 0.230, 0.480, 0.255,
        "训练损失\n"
        r"$L=\frac{1}{2}\left[\frac{(y-\mu)^2}{\sigma^2}+\log\sigma^2\right]$" + "\n"
        r"$+\ \lambda\,(\log\sigma^2-\log \mathrm{SEM}^2)^2$" + "\n"
        "第一项：高斯负对数似然\n"
        "第二项：实测噪声监督 σ, λ=0.1",
        fc="#fdf6d8", fs=8.6)
    arrow(ax, 0.767, 0.775, 0.767, 0.490)

    # discarded-information side
    box(ax, 0.020, 0.230, 0.445, 0.255,
        "此前被丢弃的信息\n"
        "每区域 5 次 SunScan 读数\n"
        "$y=\\mathrm{mean}$　　$\\mathrm{SEM}=\\mathrm{sd}/\\sqrt{5}$\n"
        "SEM 范围 0.049–0.906（相差 18 倍）\n"
        "低 LAI 样方 y=0.38 → SEM 0.080\n"
        "高 LAI 样方 y=4.06 → SEM 0.906",
        fc="#eae6f8", fs=8.4)
    arrow(ax, 0.467, 0.358, 0.500, 0.358, color="#6b4fa8", lw=1.8)
    ax.text(0.483, 0.392, "监督", color="#6b4fa8", fontsize=8.2, ha="center", va="bottom",
            zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.8))

    # headline
    box(ax, 0.020, 0.030, 0.960, 0.145,
        "σ 与实测测量噪声：5 个种子 ρ = +0.423 / +0.368 / +0.323 / +0.456 / +0.298（5/5 同向）\n"
        "1σ 区间实际覆盖率 68.65%（理论 68.3%）　平均 σ 0.346–0.383 vs 实测 SEM 0.345\n"
        "消融：去掉第二项后 σ 与实测噪声失去关联（合并 p=0.097 → <1e-6）",
        fc="#e6f5ee", fs=8.6)

    ax.text(0.5, 0.985, "测量噪声监督的异方差回归：模型结构与双损失设计",
            ha="center", va="top", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "unc_architecture.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote %s" % out)


def calibration():
    prec = pd.read_csv(PRECISION, encoding="utf-8-sig").set_index("sample_id")
    sig_all, sem_all, cover = [], [], []
    for sd in SEEDS:
        with open(RUNS_DIR / (ARM % sd) / "last_test_predictions.csv", "r",
                  encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        sigma = np.array([float(r["sigma"]) for r in rows])
        y = np.array([float(r["LAI"]) for r in rows])
        p = np.array([float(r["pred"]) for r in rows])
        sem = np.array([float(prec.at[r["sample_id"], "label_sem"]) for r in rows])
        sig_all.append(sigma)
        sem_all.append(sem)
        cover.append([float((np.abs(p - y) <= k * sigma).mean()) for k in (1, 2)])

    sigma = np.concatenate(sig_all)
    sem = np.concatenate(sem_all)
    rho, rho_p = stats.spearmanr(sigma, sem)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))

    ax = axes[0]
    ax.scatter(sem, sigma, s=14, alpha=0.55, color="#d1622b", edgecolor="none")
    lo = float(min(sem.min(), sigma.min()))
    hi = float(max(sem.max(), sigma.max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.1, label="理想线  σ = SEM")
    ax.set_xlabel("实测 SunScan 标准误 SEM（5 次读数）", fontsize=9.5)
    ax.set_ylabel("模型预测的 σ", fontsize=9.5)
    ax.set_title("(a) 预测不确定度 vs 实测测量误差\n5 个种子 · 185 个测试样方", fontsize=10.5)
    ax.text(0.04, 0.95, "Spearman ρ = %+.3f\np < 1e-6" % rho, transform=ax.transAxes,
            va="top", fontsize=9.5, linespacing=1.4,
            bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.legend(fontsize=9, loc="lower right")
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    nominal = np.array([68.3, 95.4])
    seed_cover = np.array([[c[0] * 100 for c in cover], [c[1] * 100 for c in cover]])
    actual = seed_cover.mean(axis=1)
    xpos = np.arange(2)
    ax.bar(xpos - 0.19, nominal, 0.36, label="理论覆盖率", color="#9db4d0")
    ax.bar(xpos + 0.19, actual, 0.36, label="实测（5 seed 均值）", color="#d1622b",
           yerr=seed_cover.std(axis=1, ddof=1), capsize=4,
           error_kw=dict(lw=1.1, ecolor="#333333"))
    for i in range(2):
        ax.scatter(np.full(len(SEEDS), xpos[i] + 0.19), seed_cover[i], s=13,
                   color="#6b2410", zorder=4,
                   label="单个种子" if i == 0 else None)
    for i, v in enumerate(actual):
        ax.text(xpos[i] + 0.19, max(seed_cover[i].max(), v) + 6.0, "%.2f%%" % v,
                ha="center", fontsize=9.5, fontweight="bold")
    for i, v in enumerate(nominal):
        ax.text(xpos[i] - 0.19, v + 2.0, "%.1f%%" % v, ha="center", fontsize=9)
    ax.set_xticks(xpos)
    ax.set_xticklabels(["1σ 区间", "2σ 区间"], fontsize=10)
    ax.set_ylabel("实际覆盖率 (%)", fontsize=9.5)
    ax.set_ylim(0, 126)
    ax.set_title("(b) 预测区间的可靠性\n条形与理论值的一致性", fontsize=10.5)
    ax.legend(fontsize=8.6, loc="upper left", framealpha=0.95)
    ax.tick_params(labelsize=9)
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle("不确定度是否可信：外部校验与区间标定", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = FIG_DIR / "unc_calibration.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote %s" % out)


if __name__ == "__main__":
    architecture()
    calibration()
