"""Why the GeM family helps Anling but hurts Yangduo.

Compares the last-checkpoint test predictions of the baseline and the three
pooling variants per site, and reads back the learned GeM exponent from each
checkpoint so the "more peaky pooling" hypothesis can be checked directly.
"""
import csv

import numpy as np
import torch

from config import RUNS_DIR

SEEDS = (42, 43, 44)
ARMS = (
    ("baseline", "v9_effb2"),
    ("gem p=3", "basic_b2_gem_s%d"),
    ("gem p=6", "basic_b2_gemp6_s%d"),
    ("gem cov", "basic_b2_gemcov_s%d"),
)
BASE = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44"}


def run_name(fmt, sd):
    return BASE[sd] if fmt.endswith("v9_effb2") else fmt % sd


def load_preds(run):
    rows = []
    with open(RUNS_DIR / run / "last_test_predictions.csv", "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append((r["location"], float(r["LAI"]), float(r["pred"])))
    return rows


def learned_p(run):
    path = RUNS_DIR / run / "last.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    sd = state.get("state_dict", state)
    for k, v in sd.items():
        if k.endswith("gem.p"):
            return float(v)
    return None


def loc_stats(rows_by_seed, loc):
    t = np.concatenate([np.array([r[1] for r in rows if r[0] == loc]) for rows in rows_by_seed])
    p = np.concatenate([np.array([r[2] for r in rows if r[0] == loc]) for rows in rows_by_seed])
    err = p - t
    slope = float(np.polyfit(t, p, 1)[0])
    return {
        "n": len(t),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "bias": float(err.mean()),
        "slope": slope,
        "true_sd": float(t.std(ddof=1)),
        "pred_sd": float(p.std(ddof=1)),
    }


def main():
    print("=== per-site behaviour of the last checkpoint (3 seeds pooled) ===")
    print("%-10s %-9s %-4s %-8s %-8s %-8s %-8s %-8s"
          % ("arm", "site", "n", "bias", "RMSE", "slope", "true_sd", "pred_sd"))
    for tag, fmt in ARMS:
        rows_all = []
        for sd in SEEDS:
            rows_all.extend(load_preds(run_name(fmt, sd)))
        for loc in ("AL", "YD"):
            s = loc_stats([rows_all], loc)
            print("%-10s %-9s %-4d %+-8.3f %-8.3f %-8.3f %-8.3f %-8.3f"
                  % (tag, loc, s["n"], s["bias"], s["rmse"], s["slope"],
                     s["true_sd"], s["pred_sd"]))
        print()

    print("=== learned GeM exponent p (init 3 for p3/cov, 6 for p6) ===")
    for tag, fmt in ARMS:
        if fmt.endswith("v9_effb2"):
            continue
        vals = []
        for sd in SEEDS:
            v = learned_p(run_name(fmt, sd))
            vals.append(v)
        print("%-10s %s" % (tag, "  ".join("n/a" if v is None else "%.3f" % v for v in vals)))

    print("\n=== prediction spread vs truth: does pooling exaggerate variation? ===")
    print("ratio pred_sd/true_sd > 1 means the arm amplifies differences between quadrats")
    for tag, fmt in ARMS:
        rows_all = []
        for sd in SEEDS:
            rows_all.extend(load_preds(run_name(fmt, sd)))
        for loc in ("AL", "YD"):
            s = loc_stats([rows_all], loc)
            print("%-10s %-3s ratio %.3f" % (tag, loc, s["pred_sd"] / s["true_sd"]))
        print()


if __name__ == "__main__":
    main()
