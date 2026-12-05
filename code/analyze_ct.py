"""Paired analysis: batch-4 baseline vs batch-4 CNN+Transformer.

Batch size had to be lowered from 8 to 4 because the machine's GPU/host memory
state no longer supported batch 8 (the identical baseline config that had
previously completed 60 epochs began failing). Both arms run at batch 4, so the
comparison still isolates the architecture.
"""
import json

import numpy as np
from scipy import stats

from config import RUNS_DIR

SEEDS = (42, 43, 44)


def load(run):
    with open(RUNS_DIR / run / "metrics.json", "r", encoding="utf-8-sig") as fh:
        data = json.load(fh)
    return data["last"]["test"], data["best"]["test"]


def summarise(vals, label):
    v = np.asarray(vals, dtype=float)
    t, p = stats.ttest_1samp(v, 0.0)
    print("%-18s mean %+.4f  sd %.4f  positive %d/%d  t=%+.2f  p=%.4f"
          % (label, v.mean(), v.std(ddof=1), int((v > 0).sum()), len(v), t, p))


def main():
    print("=== paired deltas (CNN+Transformer - baseline), batch 4, 3 seeds ===")
    d_last, d_best, d_al, d_yd = [], [], [], []
    print("%-6s %-9s %-9s %-9s %-9s %-9s"
          % ("seed", "base_last", "ct_last", "dR2", "dAL", "dYD"))
    for sd in SEEDS:
        base_l, base_b = load("b4_base_s%d" % sd)
        ct_l, ct_b = load("b4_ct_s%d" % sd)
        dal = ct_l["per_location"]["AL"]["R2"] - base_l["per_location"]["AL"]["R2"]
        dyd = ct_l["per_location"]["YD"]["R2"] - base_l["per_location"]["YD"]["R2"]
        d_last.append(ct_l["R2"] - base_l["R2"])
        d_best.append(ct_b["R2"] - base_b["R2"])
        d_al.append(dal)
        d_yd.append(dyd)
        print("%-6d %-9.4f %-9.4f %+-9.4f %+-9.4f %+-9.4f"
              % (sd, base_l["R2"], ct_l["R2"], ct_l["R2"] - base_l["R2"], dal, dyd))

    print()
    summarise(d_last, "overall R2 (last)")
    summarise(d_best, "overall R2 (best)")
    summarise(d_al, "Anling R2")
    summarise(d_yd, "Yangduo R2")

    print("\n=== 3-seed mean +- sd (last checkpoint) ===")
    print("%-18s %-17s %-9s %-9s %-9s" % ("arm", "overall R2", "RMSE", "AL", "YD"))
    for kind, tag in (("base", "baseline (GAP)"), ("ct", "CNN+Transformer")):
        r2 = np.array([load("b4_%s_s%d" % (kind, sd))[0]["R2"] for sd in SEEDS])
        rmse = np.array([load("b4_%s_s%d" % (kind, sd))[0]["RMSE"] for sd in SEEDS])
        al = np.array([load("b4_%s_s%d" % (kind, sd))[0]["per_location"]["AL"]["R2"] for sd in SEEDS])
        yd = np.array([load("b4_%s_s%d" % (kind, sd))[0]["per_location"]["YD"]["R2"] for sd in SEEDS])
        print("%-18s %.4f +- %.4f  %-9.4f %-9.4f %-9.4f"
              % (tag, r2.mean(), r2.std(ddof=1), rmse.mean(), al.mean(), yd.mean()))

    print("\n=== reference: earlier batch-8 runs, same split (not directly comparable) ===")
    runs = ("v9_effb2", "v9_effb2_seed43", "v9_effb2_seed44")
    ref = [load(r)[0]["R2"] for r in runs]
    ref_al = [load(r)[0]["per_location"]["AL"]["R2"] for r in runs]
    ref_yd = [load(r)[0]["per_location"]["YD"]["R2"] for r in runs]
    print("baseline B2 @batch8  R2 %.4f +- %.4f   AL %.4f   YD %.4f"
          % (np.mean(ref), np.std(ref, ddof=1), np.mean(ref_al), np.mean(ref_yd)))


if __name__ == "__main__":
    main()
