"""Characterise where the baseline loses accuracy: Anling vs Yangduo.

Read-only diagnosis on the saved last-checkpoint test predictions of the three
avg-pool batch-8 baseline seeds. No training, so it can run while the GPU is busy.

Questions this answers:
  1. Is the Yangduo error mostly bias (a constant offset) or scatter?
  2. How much of it is explained by its narrower LAI range (range restriction)?
  3. Does the error depend on LAI level, i.e. are low-LAI quadrats the problem?
  4. Do the four views disagree more at Yangduo (a fusion problem) or agree?
"""
import csv
from pathlib import Path

import numpy as np
from scipy import stats

from config import RUNS_DIR

SEEDS = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44"}


def load(run):
    path = RUNS_DIR / run / "last_test_predictions.csv"
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "location": r["location"],
                "lai": float(r["LAI"]),
                "pred": float(r["pred"]),
                "w": np.array([float(r["w1"]), float(r["w2"]), float(r["w3"]), float(r["w4"])]),
            })
    return rows


def report(rows_by_seed, tag):
    print("\n" + "=" * 78)
    print("== %s" % tag)
    print("=" * 78)

    for loc in ("AL", "YD"):
        print("\n--- %s ---" % ("Anling" if loc == "AL" else "Yangduo"))
        print("%-6s %-8s %-8s %-8s %-8s %-8s %-8s"
              % ("seed", "n", "bias", "RMSE", "MAE", "slope", "R2"))
        all_true, all_pred = [], []
        for sd, rows in rows_by_seed.items():
            sub = [r for r in rows if r["location"] == loc]
            t = np.array([r["lai"] for r in sub])
            p = np.array([r["pred"] for r in sub])
            err = p - t
            slope, _ = np.polyfit(t, p, 1)
            ss_res = float(((t - p) ** 2).sum())
            ss_tot = float(((t - t.mean()) ** 2).sum())
            r2 = 1.0 - ss_res / ss_tot
            print("%-6d %-8d %+-8.3f %-8.3f %-8.3f %-8.3f %-8.3f"
                  % (sd, len(sub), err.mean(), np.sqrt((err ** 2).mean()),
                     np.abs(err).mean(), slope, r2))
            all_true.append(t)
            all_pred.append(p)

        t = np.concatenate(all_true)
        p = np.concatenate(all_pred)
        slope, intercept = np.polyfit(t, p, 1)
        # calibration: what the RMS error would be if we removed mean bias and slope error
        print("  LAI range %.2f-%.2f (span %.2f), sd %.3f"
              % (t.min(), t.max(), t.max() - t.min(), t.std(ddof=1)))
        print("  pooled fit: pred = %.3f * true %+.3f   (slope<1 means shrinkage to the mean)"
              % (slope, intercept))
        print("  bias-removed RMSE %.3f   slope-corrected RMSE %.3f   raw RMSE %.3f"
              % (np.sqrt(((p - t - (p - t).mean()) ** 2).mean()),
                 np.sqrt((((p - intercept) / slope - t) ** 2).mean()),
                 np.sqrt(((p - t) ** 2).mean())))

        # does the error depend on the LAI level?
        err = p - t
        rho, pval = stats.spearmanr(t, err)
        print("  Spearman(LAI, error) rho=%+.3f p=%.4f  -> %s"
              % (rho, pval, "error grows with LAI" if rho > 0.2 else
                 ("error shrinks with LAI" if rho < -0.2 else "no monotone trend")))
        low = t <= np.median(t)
        print("  low half (LAI<=%.2f): bias %+.3f RMSE %.3f | high half: bias %+.3f RMSE %.3f"
              % (np.median(t), err[low].mean(), np.sqrt((err[low] ** 2).mean()),
                 err[~low].mean(), np.sqrt((err[~low] ** 2).mean())))

        # view agreement
        ent = np.array([-(r["w"] * np.log(np.clip(r["w"], 1e-9, None))).sum() for r in rows
                        if r["location"] == loc])
        maxw = np.array([r["w"].max() for r in rows if r["location"] == loc])
        print("  attention entropy %.3f (max possible %.3f), mean max weight %.3f"
              % (ent.mean(), np.log(4), maxw.mean()))


def main():
    rows_by_seed = {sd: load(run) for sd, run in SEEDS.items()}
    report(rows_by_seed, "baseline avg-pool, batch 8, last checkpoint (3 seeds)")

    # combined seed ensemble: averaging the three seeds shrinks variance
    print("\n" + "=" * 78)
    print("== 3-seed average of predictions (same regions)")
    print("=" * 78)
    ids = [r["location"] for r in rows_by_seed[42]]
    stats_by_loc = {}
    for loc in ("AL", "YD"):
        idx = [i for i, l in enumerate(ids) if l == loc]
        t = np.array([rows_by_seed[42][i]["lai"] for i in idx])
        p = np.mean([[rows_by_seed[sd][i]["pred"] for i in idx] for sd in SEEDS], axis=0)
        err = p - t
        ss_res = float(((t - p) ** 2).sum())
        ss_tot = float(((t - t.mean()) ** 2).sum())
        rmse = float(np.sqrt((err ** 2).mean()))
        stats_by_loc[loc] = (len(idx), 1 - ss_res / ss_tot, rmse, err.mean(), t.std(ddof=1))
        print("%s: n=%d R2 %.4f RMSE %.4f bias %+.4f true_sd %.3f"
              % (loc, len(idx), 1 - ss_res / ss_tot, rmse, err.mean(), t.std(ddof=1)))

    t_all = np.array([r["lai"] for r in rows_by_seed[42]])
    p_all = np.mean([[r["pred"] for r in rows_by_seed[sd]] for sd in SEEDS], axis=0)
    ss_res = float(((t_all - p_all) ** 2).sum())
    ss_tot = float(((t_all - t_all.mean()) ** 2).sum())
    print("all: n=%d R2 %.4f RMSE %.4f"
          % (len(t_all), 1 - ss_res / ss_tot, np.sqrt(((p_all - t_all) ** 2).mean())))

    # Range restriction: R2 = 1 - MSE/Var(true). The two sites have very different
    # true spread, so the same absolute error gives a very different R2.
    print("\n" + "=" * 78)
    print("== range restriction: R2 rescales the same absolute error")
    print("=" * 78)
    sd_all = t_all.std(ddof=1)
    for loc, (n, r2, rmse, bias, sd) in stats_by_loc.items():
        print("%s  RMSE %.4f / true_sd %.3f = %.3f (normalised)"
              % (loc, rmse, sd, rmse / sd))
        print("     its R2 if it had the pooled true spread (sd %.3f): %.4f"
              % (sd_all, 1 - (rmse / sd_all) ** 2))



if __name__ == "__main__":
    main()
