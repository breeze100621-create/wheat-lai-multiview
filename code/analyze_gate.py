"""Fusion analysis: is the view gate really dynamic, and does making it dynamic help?

Four questions:

1. How far is each gate from uniform? (attention entropy vs ln 4, max weight vs 0.25)
   A gate that sits at 97% of maximum entropy is dynamic in code only.
2. Does the gate vary *for a reason*? Correlating the per-sample concentration with
   the absolute prediction error tests whether "paying attention to one view" ever
   pays off.
3. Do the weights track LAI level? That would mean the gate is responding to canopy
   density / lighting rather than to view quality.
4. Do any external image-quality signals predict the error at all? If not, a
   quality-conditioned gate has nothing to condition on. Read from the original
   project's shadow audit (never modified, read-only).

Run after the fusion ablation finishes; arms that are missing are skipped.
"""
import csv

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_DIR, PROJECT_ROOT, RUNS_DIR

BASELINE = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44",
            45: "v9_effb2_seed45", 46: "v9_effb2_seed46"}
ALL_SEEDS = (42, 43, 44, 45, 46)
ARMS = (
    ("attention (current)", "fuse_none", BASELINE),
    ("static 4 weights", "fuse_static_s%d", None),
    ("joint gate on concat", "fuse_joint_s%d", None),
)
SHADOW_AUDIT = (PROJECT_ROOT.parent / "wheat_LAI_project" / "outputs"
                / "shadow_quality_audit" / "shadow_quality_audit_final.xlsx")


def read_preds(run):
    with open(RUNS_DIR / run / "last_test_predictions.csv", "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def weights_of(rows):
    return np.array([[float(r["w%d" % k]) for k in (1, 2, 3, 4)] for r in rows])


def gate_stats(W, tag):
    ent = -(W * np.log(np.clip(W, 1e-9, None))).sum(axis=1)
    print("  %-16s mean %s  sd %s  entropy %.4f/%.4f (%.1f%%)  maxw %.3f"
          % (tag, np.round(W.mean(axis=0), 3), np.round(W.std(axis=0, ddof=1), 3),
             ent.mean(), np.log(4), 100 * ent.mean() / np.log(4), W.max(axis=1).mean()))
    return ent.mean()


def main():
    print("=" * 92)
    print("1/2/3. Gate behaviour on the 37 test regions (per-sample weights from the runs)")
    print("=" * 92)
    summary = {}
    for tag, fmt, fixed in ARMS:
        if fixed is not None:
            runs = [fixed[sd] for sd in ALL_SEEDS if (RUNS_DIR / fixed[sd]).exists()]
        else:
            runs = [fmt % sd for sd in ALL_SEEDS
                    if (RUNS_DIR / (fmt % sd) / "last_test_predictions.csv").exists()]
        if not runs:
            print("  %-22s (no finished runs)" % tag)
            continue
        W, Y, E = [], [], []
        for run in runs:
            rows = read_preds(run)
            W.append(weights_of(rows))
            Y.append(np.array([float(r["LAI"]) for r in rows]))
            E.append(np.abs(np.array([float(r["pred"]) - float(r["LAI"]) for r in rows])))
        W, Y, E = np.concatenate(W), np.concatenate(Y), np.concatenate(E)
        ent = gate_stats(W, tag)
        rho_e, p_e = stats.spearmanr(W.max(axis=1), E)
        rho_y, p_y = stats.spearmanr(W[:, 0], Y)
        print("     %d runs, %d samples | spearman(concentration, |error|) = %+.3f (p=%.3f)"
              " | spearman(w1, LAI) = %+.3f (p=%.4f)"
              % (len(runs), len(W), rho_e, p_e, rho_y, p_y))
        summary[tag] = (ent, rho_e, p_e)

    print("\n" + "=" * 92)
    print("4. Accuracy: does making the gate dynamic change anything?")
    print("=" * 92)
    base = {}
    for sd, run in BASELINE.items():
        rows = read_preds(run)
        t = np.array([float(r["LAI"]) for r in rows])
        p = np.array([float(r["pred"]) for r in rows])
        base[sd] = 1.0 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    print("  baseline raw R2 over 5 seeds: %.4f" % np.mean([base[s] for s in ALL_SEEDS]))
    print("  %-22s %-6s %-9s %-9s %-12s" % ("arm", "seeds", "raw R2", "delta", "positive"))
    for tag, fmt, fixed in ARMS[1:]:
        vals, deltas = [], []
        for sd in ALL_SEEDS:
            run = fmt % sd
            if not (RUNS_DIR / run / "last_test_predictions.csv").exists():
                continue
            rows = read_preds(run)
            t = np.array([float(r["LAI"]) for r in rows])
            p = np.array([float(r["pred"]) for r in rows])
            r2 = 1.0 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
            vals.append(r2)
            deltas.append(r2 - base[sd])
        if not vals:
            print("  %-22s (no finished runs)" % tag)
            continue
        d = np.array(deltas)
        print("  %-22s %-6d %-9.4f %+-9.4f %d/%d"
              % (tag, len(vals), np.mean(vals), d.mean(), int((d > 0).sum()), len(d)))
        if len(d) > 1 and not np.allclose(d, d[0]):
            t_, p_ = stats.ttest_1samp(d, 0.0)
            print("      paired t = %+.2f, p = %.4f" % (t_, p_))

    print("\n" + "=" * 92)
    print("5. Is there any external image-quality signal a gate could condition on?")
    print("=" * 92)
    audit = SHADOW_AUDIT
    if not audit.exists():
        print("  shadow audit workbook not found, skipped")
        return
    try:
        corr = pd.read_excel(audit, sheet_name="相关性")
    except Exception as exc:  # noqa: BLE001 - workbook layout is outside our control
        print("  could not read the correlation sheet: %s" % exc)
        return
    abs_err = corr[corr["error_metric"] == "absolute_error"]
    print("  %-34s %-9s %-9s" % ("quality metric", "spearman", "p"))
    for _, row in abs_err.iterrows():
        print("  %-34s %+.3f     %.3f"
              % ("%s (%s)" % (row["quality_metric"], row["split"]), row["spearman_rho"], row["p_value"]))
    sig = abs_err[abs_err["p_value"] < 0.05]
    print("\n  metrics with p<0.05: %d of %d -> %s"
          % (len(sig), len(abs_err),
             "usable as a gating cue" if len(sig) else "no image-quality cue predicts the error"))


if __name__ == "__main__":
    main()
