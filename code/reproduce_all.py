"""Run the analysis chain that produces every number in the manuscript.

Each step reads saved artefacts under ``runs/`` and ``data/`` and prints the values that appear in the
paper; nothing here trains a model or needs a GPU. Figures 2-4 are written to
``docs/manuscript/figures/``.

Usage:
    python code/reproduce_all.py
    python code/reproduce_all.py --figures-only
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STEPS = [
    ("label_noise.py", "ICC(1,1), ICC(1,5) and the R2 each one caps", "data/labels/readings.csv"),
    ("report_runs.py", "backbone sweep of Table 1", "runs"),
    ("analyze_limits.py", "ceiling, error budget, irreducible vs addressable", "results/limit_analysis.json"),
    ("analyze_view_and_ceiling.py", "ceiling-normalised score", "runs"),
    ("analyze_uq_baselines.py", "six uncertainty estimators of Table 4", "data/features/region_label_precision.csv"),
    ("analyze_gate.py", "fusion ablation and gate diagnostics of Table 5", "runs"),
    ("make_manuscript_figures.py", "Figures 2, 3 and 4", "runs"),
]

# These need the canopy images, which are available on request rather than
# deposited, so they are run only when data/images/ is present.
IMAGE_STEPS = [
    ("analyze_perspective.py", "Table S5, cost of an 8 % and 12 % corner error", "data/images"),
    ("make_fig1.py", "Figure 1, from the four rectified views", "data/images"),
]



def run(script, needs):
    path = ROOT / "code" / script
    if not path.exists():
        return "missing script", None
    if not (ROOT / needs).exists():
        return "skipped, %s not present" % needs, None
    proc = subprocess.run([sys.executable, str(path)], cwd=str(ROOT),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace")
    tail = [l for l in proc.stdout.strip().splitlines() if l.strip()][-3:]
    return ("ok" if proc.returncode == 0 else "FAILED (exit %d)" % proc.returncode), tail


def main():
    figures_only = "--figures-only" in sys.argv
    steps = IMAGE_STEPS if figures_only else STEPS + IMAGE_STEPS

    failures = 0
    skipped = 0
    for script, what, needs in steps:
        status, tail = run(script, needs)
        print("\n%-32s %-19s %s" % (script, status, what))
        for line in tail or []:
            print("    " + line)
        if status.startswith("FAILED"):
            failures += 1
        elif status.startswith("skipped"):
            skipped += 1

    print("\n%d of %d steps failed, %d skipped for missing inputs"
          % (failures, len(steps), skipped))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
