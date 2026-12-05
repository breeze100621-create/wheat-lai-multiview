# Measurement-noise-supervised multi-view network for LAI estimation from smartphone canopy images

Code and derived data for the manuscript *A measurement-noise-supervised multi-view network for
leaf-area-index estimation from smartphone canopy images*.

The paper estimates the leaf area index (LAI) of winter wheat from four rectified smartphone views of a
0.25 m² quadrat, and carries the precision of the reference measurement inside the model: a variance head
is anchored to the standard error of the retained ceptometer readings. On 243 sampling regions a
five-seed ensemble reaches R² = 0.9038 against a label-reliability ceiling of ICC(1,5) = 0.903.

## Citation

    Wang W., Su S., Sun Q., Ji G., Huang F. (2026). A measurement-noise-supervised multi-view
    network for leaf-area-index estimation from smartphone canopy images. Applied Intelligence.
    Data:    https://doi.org/10.5281/zenodo.24845924
    Code:    https://doi.org/10.5281/zenodo.24845803

`CITATION.cff` carries the same record in machine-readable form. Zenodo reads it when a release is
archived, so keep the two in step.

## Licence

| Part | Licence |
|---|---|
| Code (`code/`, `configs/`) | MIT, see `LICENSE` |
| Data, derived tables, predictions | CC BY 4.0, see `DATA_LICENSE` |

## What this repository contains

| Path | Contents | Size |
|---|---|---|
| `code/` | Training, evaluation, analysis and figure scripts | 0.5 MB |
| `configs/` | One JSON per training run (174 files) | 0.2 MB |
| `data/labels/source/LAI_labels.xlsx` | Authoritative label workbook: the five readings per region and the label, one row per region | 26 KB |
| `data/labels/readings.csv` | The 1215 individual readings in long form (5 per region) | 117 KB |
| `data/labels/LAI_labels.csv` | Per-image LAI table (972 rows, four views per region) | 51 KB |
| `data/features/region_label_precision.csv` | Per-region reading count, mean, standard deviation and standard error (243 rows). Every ICC and error-budget number is built from this file | 25 KB |
| `data/splits/` | Region-level train/validation/test splits for the primary partition, the two cross-site partitions and the five cross-validation folds | 0.6 MB |
| `results/` | Aggregated run comparison, held-out predictions, limit analysis, uncertainty comparison | 24 KB |
| `runs/*/last_*_predictions.csv`, `runs/*/metrics.json` | Per-region predictions and metrics for every reported run (636 CSVs, 169 JSON files) | 3.9 MB |

About 5 MB in total, plus the code.

## What is not in this repository

Available from the corresponding author on reasonable request:

- the 972 canopy images (713 MB)
- the five trained EfficientNet-B2 checkpoints (about 175 MB)
- the field notebooks, which identify individual operators and parcels

The 12 GB training log directory is not retained. Every number in the manuscript is reproduced by the
predictions and tables that are deposited here.

## Environment

    Python 3.10
    PyTorch 2.5.1, CUDA 12.1
    timm 1.0.24
    numpy, pandas, scipy, scikit-learn, matplotlib

    pip install -r requirements.txt

`code/config.py` resolves the project root from the `WHEAT_LAI_ROOT` environment variable and falls back
to the repository root, so a fresh clone needs no edits.

## Reproducing the reported numbers

Every analysis below reads saved artefacts. No training and no GPU are required.

    python code/label_noise.py               # ICC(1,1), ICC(1,5) and the R2 each one caps
    python code/report_runs.py               # backbone sweep of Table 1
    python code/analyze_limits.py            # ceiling, error budget, irreducible vs addressable
    python code/analyze_view_and_ceiling.py  # ceiling-normalised score
    python code/analyze_uq_baselines.py      # the six uncertainty estimators of Table 4
    python code/analyze_gate.py              # fusion ablation and gate diagnostics of Table 5
    python code/make_manuscript_figures.py   # Figures 2, 3 and 4

`code/reproduce_all.py` runs those in order. On a fresh clone it reports `0 of 9 steps failed,
2 skipped for missing inputs`: `analyze_perspective.py` and `make_fig1.py` need `data/images/`, which is
available on request rather than deposited, so they skip themselves instead of failing. Everything else,
including all five tables and Figures 2-4, reproduces from the archive alone.

One artefact is produced by a GPU script rather than read: the MC dropout row of Table 4.
`code/mc_dropout_eval.py` writes `runs/noise_nll_sem_s42/mc_dropout_test.csv`, which
`analyze_uq_baselines.py` then picks up. MC dropout is stochastic, so the deposited CSV is the mean over
five RNG seeds and the seed list is fixed on the command line:

    python code/mc_dropout_eval.py noise_nll_sem_s42 --passes 30 --split test --seeds 42,43,44,45,46

Per-seed coverage ranges from 0.378 to 0.514 around the reported 0.432; the range is stated in the Table 4
caption.

Retraining needs the images and a GPU. The ensemble is six configs:

    python code/train.py --config configs/v9_effb2.json
    python code/train.py --config configs/v9_effb2_seed43.json
    ... through configs/v9_effb2_seed46.json

## From manuscript item to the file that produces it

| Manuscript item | Script | Reads |
|---|---|---|
| Table 1, backbone sweep | `code/report_runs.py`, `code/summarize_experiments.py` | `runs/*/metrics.json` -> `results/all_runs.csv` |
| Table 2, site reliability and ceiling-normalised score | `code/label_noise.py` (ICC), `code/analyze_view_and_ceiling.py` | `data/features/region_label_precision.csv`, `runs/v9_effb2*/last_test_predictions.csv` |
| Table 3, error budget | `code/analyze_limits.py` | `region_label_precision.csv`, prediction CSVs |
| Table S5 in Online Resource 1, corner-annotation sensitivity | `code/analyze_perspective.py` | `data/images/`, `runs/v9_effb2*/` |
| Table 4, six uncertainty estimators | `code/analyze_uq_baselines.py` | `region_label_precision.csv`, `runs/noise_nll_sem_*/`, `runs/noise_nll_*/` |
| Table 5, fusion ablation | `code/analyze_gate.py` | `runs/fuse_*/`, `runs/basic_b2_*/` predictions |
| Figure 1, four rectified views | `code/make_fig1.py` | `data/images/AD1_R01_I{1,2,3,4}_YD.jpg` |
| Figure 2, reliability ceiling | `code/make_manuscript_figures.py` (`fig_reliability`) | `runs/v9_effb2*/last_test_predictions.csv` |
| Figure 3, predicted vs measured | `code/make_manuscript_figures.py` (`fig_scatter`) | `runs/v9_effb2*/last_{test,val}_predictions.csv` |
| Figure 4, uncertainty diagnostics | `code/make_manuscript_figures.py` (`fig_uncertainty`) | `region_label_precision.csv`, `runs/noise_nll_sem_*/` |

Two groups of numbers in `make_manuscript_figures.py` are typed as constants instead of being recomputed:
the ICC(1,5) ceilings that form the bars of Figure 2, and the per-site five-seed R² means and standard
deviations. Both are produced by `code/label_noise.py` and `results/all_runs.csv`; the values are
transcribed so the plotting script does not depend on the training artefacts.

No script in this list calls `hash()`, reads an unseeded RNG for a reported number, or depends on the
order in which a dict was built. Two seeds are fixed on purpose and both are on the command line:
`--seed` in `mc_dropout_eval.py` and the `zlib.crc32` seed inside `analyze_perspective.py`.

## Contact

Feng Huang (corresponding author), College of Science, China Agricultural University, Beijing 100083,
China.
