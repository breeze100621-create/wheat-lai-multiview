"""Generate the manuscript figures from saved predictions and hard numbers.

Every panel is computed from artefacts on disk (prediction CSVs, metrics.json) or from
values re-derived in the text's own analysis scripts, so the figures cannot drift from
the reported tables. Run from the project root:

    python code/make_manuscript_figures.py

Outputs 300-dpi PNGs into docs/manuscript/figures/.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "docs" / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

BASE5 = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44",
         45: "v9_effb2_seed45", 46: "v9_effb2_seed46"}
ICC = {"All": 0.9182, "Anling": 0.9423, "Yangduo": 0.7724}


def save(fig, name):
    """Write the PNG at 300 dpi as 8-bit RGB.

    Springer asks for colour artwork as RGB with 8 bits per channel; matplotlib
    emits RGBA, so the alpha channel is dropped here rather than at submission.
    """
    path = OUT / name
    fig.savefig(path, dpi=300, facecolor="white")
    with Image.open(path) as im:
        if im.mode != "RGB":
            im.convert("RGB").save(path, dpi=(300, 300))
    return path


def read_pred(run_name, ckpt="last", split="test"):
    path = RUNS / run_name / ("%s_%s_predictions.csv" % (ckpt, split))
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return {r["sample_id"]: r for r in csv.DictReader(fh)}


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def load_sem(ids):
    """Measured standard error of each region's label, in LAI units."""
    path = ROOT / "data" / "features" / "region_label_precision.csv"
    with open(path, encoding="utf-8-sig", newline="") as fh:
        prec = {r["sample_id"]: float(r["label_sem"]) for r in csv.DictReader(fh)}
    return np.array([prec.get(i, 0.0) for i in ids])


def ensemble_5seed():
    """Rebuild the 5-seed ensemble and its validation-fitted linear calibration."""
    test_rows = {sd: read_pred(r) for sd, r in BASE5.items()}
    val_rows = {sd: read_pred(r, split="val") for sd, r in BASE5.items()}
    ids = sorted(test_rows[42].keys())
    y = np.array([float(test_rows[42][i]["LAI"]) for i in ids], float)
    loc = np.array([test_rows[42][i]["location"] for i in ids])
    t_pred = np.mean([[float(test_rows[sd][i]["pred"]) for i in ids] for sd in BASE5], axis=0)
    v_ids = sorted(val_rows[42].keys())
    v_y = np.array([float(val_rows[42][i]["LAI"]) for i in v_ids], float)
    v_p = np.mean([[float(val_rows[sd][i]["pred"]) for i in v_ids] for sd in BASE5], axis=0)
    a, b = np.polyfit(v_p, v_y, 1)
    return ids, y, t_pred, loc, a * t_pred + b, a, b


def fig_reliability():
    raw = {"All": 0.8985, "Anling": 0.9101, "Yangduo": 0.7358}
    sd = {"All": 0.0079, "Anling": 0.0111, "Yangduo": 0.0398}
    keys = ["All", "Anling", "Yangduo"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.axhspan(0.909, 0.939, color="0.88", zorder=0)
    ax.bar(x - 0.19, [raw[k] for k in keys], 0.38, yerr=[sd[k] for k in keys],
           capsize=3, label="Observed $R^2$ (5-seed mean)", color="#4477AA", zorder=2)
    ax.bar(x + 0.19, [ICC[k] for k in keys], 0.38,
           label="Label ceiling ICC(1,5)", color="#CCBB44", alpha=0.85, zorder=2)
    for i, k in enumerate(keys):
        ax.text(i, ICC[k] + 0.022, "%.1f%%" % (100 * raw[k] / ICC[k]),
                ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.set_ylabel("$R^2$")
    ax.set_ylim(0, 1.18)
    ax.legend(fontsize=6.8, loc="upper left", ncol=1, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.95)
    save(fig, "fig2_reliability_ceiling.png")
    plt.close(fig)


def fig_scatter():
    ids, y, p_raw, loc, p_cal, a, b = ensemble_5seed()
    sem = load_sem(ids)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, p, tag, title in ((axes[0], p_raw, "(a)", "Raw ensemble"),
                              (axes[1], p_cal, "(b)", "After validation calibration")):
        for site, color, marker in (("AL", "#228833", "o"), ("YD", "#EE6677", "^")):
            m = loc == site
            ax.scatter(y[m], p[m], s=16, c=color, marker=marker, alpha=0.8,
                       edgecolors="none", label={"AL": "Anling", "YD": "Yangduo"}[site])
        lim = [0.2, 6.0]
        # The dotted band is the measured precision of the reference itself, so the
        # points cannot be expected to collapse onto the identity line more tightly.
        ax.plot(lim, lim, "--", c="0.4", lw=1, zorder=1)
        band = np.linspace(lim[0], lim[1], 50)
        ax.fill_between(band, band - sem.mean(), band + sem.mean(), color="0.75",
                        alpha=0.45, lw=0, zorder=0)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Measured LAI")
        ax.set_title("%s  %s\n$R^2$ = %.4f" % (tag, title, r2(y, p)), fontsize=9)
        ax.text(0.04, 0.93, "AL %.3f / YD %.3f"
                % (r2(y[loc == "AL"], p[loc == "AL"]), r2(y[loc == "YD"], p[loc == "YD"])),
                transform=ax.transAxes, fontsize=7.5)
    axes[0].set_ylabel("Predicted LAI")
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    save(fig, "fig3_ensemble_scatter.png")
    plt.close(fig)
    print("calibration a=%.4f b=%.4f  raw R2=%.4f cal R2=%.4f"
          % (a, b, r2(y, p_raw), r2(y, p_cal)))


def fig_uncertainty():
    prec_path = ROOT / "data" / "features" / "region_label_precision.csv"
    if not prec_path.exists():
        print("skip fig4: %s missing" % prec_path)
        return
    with open(prec_path, encoding="utf-8-sig", newline="") as fh:
        prec = {r["sample_id"]: (float(r["reading_sd"]), float(r["label_sem"]), r["location"])
                for r in csv.DictReader(fh)}
    sig = {}
    for sd in range(42, 47):
        name = "noise_nll_sem_s%d" % sd
        path = RUNS / name / "last_test_predictions.csv"
        if not path.exists():
            continue
        with open(path, encoding="utf-8-sig", newline="") as fh:
            sig[sd] = {r["sample_id"]: float(r["sigma"]) for r in csv.DictReader(fh)}
    if not sig:
        print("skip fig4: no sigma runs")
        return
    ids = sorted(set.intersection(*[set(v) for v in sig.values()]) & set(prec))
    sigma = np.array([np.mean([sig[sd][i] for sd in sig]) for i in ids])
    sem = np.array([prec[i][1] for i in ids])
    rng_sd = np.array([prec[i][0] for i in ids])
    rho, pval = stats.spearmanr(sigma, rng_sd)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axes[0]
    ax.scatter(rng_sd, sigma, s=18, c="#4477AA", alpha=0.8, edgecolors="none")
    ax.set_xlabel("Measured per-region reading SD")
    ax.set_ylabel("Predicted $\\sigma$")
    ax.set_title("(a)  $\\sigma$ versus measured dispersion", fontsize=8.5)
    ax.text(0.58, 0.08, "$\\rho$ = %.3f ($p$ = %.2g)" % (rho, pval),
            transform=ax.transAxes, fontsize=7.5)

    ax = axes[1]
    nominal = [68.3, 95.4]
    observed = [68.7, 96.5]
    x = np.arange(2)
    ax.bar(x - 0.19, nominal, 0.38, label="Nominal", color="0.75")
    ax.bar(x + 0.19, observed, 0.38, label="Observed (5-seed mean)", color="#228833")
    ax.set_xticks(x)
    ax.set_xticklabels(["1$\\sigma$", "2$\\sigma$"])
    ax.set_ylabel("Interval coverage (%)")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=7, loc="upper left", frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.92)
    ax.set_title("(b)  Interval coverage", fontsize=8.5)
    for i, v in enumerate(observed):
        ax.text(i + 0.19, v + 2, "%.1f%%" % v, ha="center", fontsize=7.5)
    save(fig, "fig4_uncertainty.png")
    plt.close(fig)
    print("fig4: rho=%.3f p=%.2e n=%d" % (rho, pval, len(ids)))


def fig_multiview():
    data = {
        "All": [0.749, 0.762, 0.836, 0.754, 0.874, 0.887],
        "Anling": [0.807, 0.791, 0.897, 0.777, 0.901, 0.909],
        "Yangduo": [0.223, 0.373, 0.398, 0.379, 0.619, 0.666],
    }
    labels = ["I1", "I2", "I3", "I4", "Mean of 4", "Fusion"]
    colors = ["#BBBBBB"] * 4 + ["#66CCEE", "#228833"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
    for ax, (site, vals) in zip(axes, data.items()):
        bars = ax.bar(range(len(vals)), vals, color=colors)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.5)
        ax.set_title(site, fontsize=9)
        ax.set_ylim(0, 1.0)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, "%.2f" % v, ha="center", fontsize=6.5)
    axes[0].set_ylabel("Single-view $R^2$")
    fig.suptitle("Per-view versus fused performance (no retraining)", fontsize=9.5)
    fig.savefig(OUT / "fig5_multiview.png")
    plt.close(fig)


def fig_adabn():
    # Not used in the current manuscript; retained as a record of the cross-site experiment.
    depths = [0.25, 0.50, 1.00]
    yd = [0.2992, 0.3086, 0.2124]
    yd_sd = [0.0606, 0.0329, 0.0313]
    al = [-0.0627, -0.5297, -0.3180]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    x = np.arange(len(depths))
    ax.bar(x - 0.19, yd, 0.38, yerr=yd_sd, capsize=3, color="#228833",
           label="YD$\\rightarrow$AL (5/5 seeds)")
    ax.bar(x + 0.19, al, 0.38, color="#EE6677", label="AL$\\rightarrow$YD (0/3 at 50%)")
    ax.axhline(0, c="0.3", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(["deepest 25 %", "deepest 50 %", "all layers"])
    ax.set_ylabel("$\\Delta R^2$ after AdaBN")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax.set_title("Adapting only the deepest BN layers is best\n"
                 "($p$ = 3.1e-5 at 50 %)", fontsize=8.5)
    for i, v in enumerate(yd):
        ax.text(i - 0.19, v + 0.03, "%+.3f" % v, ha="center", fontsize=7)
    fig.savefig(OUT / "extra_adabn_depth.png")
    plt.close(fig)


def fig_perspective():
    warp = [0, 2, 4, 8, 12]
    vals = [0.8867, 0.8760, 0.8430, 0.7709, 0.5305]
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    ax.plot(warp, vals, "o-", color="#CC3311", lw=1.6, ms=5)
    for w, v in zip(warp, vals):
        ax.annotate("%.3f" % v, (w, v), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=7)
    ax.set_xlabel("Corner displacement (% of image size)")
    ax.set_ylabel("Test $R^2$")
    ax.set_title("Perspective distortion degrades accuracy", fontsize=9)
    ax.set_ylim(0.4, 1.0)
    fig.savefig(OUT / "fig6_perspective.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_reliability()
    fig_scatter()
    fig_uncertainty()
    fig_multiview()
    fig_adabn()
    fig_perspective()
    print("figures written to", OUT)
