# ANOR reproducibility materials

This repository contains the final experiments used in the current revised manuscript, assembled on 1 December 2026. Historical model versions and rejected comparisons are excluded from the formal result tables.

Repository: https://github.com/genius4869/anor-dro-reproducibility

For the Chinese guide, see [整理清单与使用说明.md](整理清单与使用说明.md).

## Quick start

Use Python 3.12 and the pinned numerical dependencies. The assembly environment was Python 3.12.9 on Windows; its exact versions and verification results are recorded under `verification/`. No commercial solver is needed. SciPy supplies HiGHS. The multi-product implementation uses a SciPy internal HiGHS interface, so use the pinned SciPy version.

```bash
python -m venv .venv
# Activate this environment using the command appropriate to your shell.
python -m pip install -r requirements.txt
python reproduce.py integrity
python reproduce.py list
python examples/minimal_ad.py
python reproduce.py report --experiments 01
python reproduce.py smoke --experiments 01
```

Run all manuscript reports, verify data and mathematics, or replay representative optimization instances:

```bash
python reproduce.py report
python reproduce.py verify
python reproduce.py smoke
```

To rerun the complete decision evaluation or independent calibration:

```bash
python reproduce.py evaluate --experiments 03
python reproduce.py calibrate --experiments 01
```

Complete calibration is considerably more expensive than reporting or smoke tests. Each module also has its own `run.py`; see its README for model selection, multiprocessing, sample generation and output options. `reproduce.py` runs modules in separate processes to isolate their solver namespaces. Its logs are written to `outputs/run_logs/`.

## What each stage does

| Stage | Input | Action |
|---|---|---|
| `report` | Saved final decisions | Recompute tables, paired statistics and figures, without optimization |
| `verify` | Frozen samples, parameters and final results | Check counts, target costs, stored manuscript numbers, sample reconstruction and module-specific independent LP checks |
| `smoke` | Representative saved instances and frozen parameters | Solve small cases and compare their decisions and costs with the archives |
| `evaluate` | All saved test instances and frozen manuscript parameters | Rerun formal decisions and save new results separately |
| `calibrate` | Independent calibration samples | Rerun the retained search and save newly selected parameters separately |
| `integrity` | SHA-256 manifest | Check the packaged inputs and code for changes |

Calibration outputs do not replace the manuscript's frozen parameters. Formal replay reads the archived configuration by default. Where alternative configuration files are supported, the module README gives the explicit argument. Reporting reads the archived final results by default, so it cannot accidentally mix a partial reevaluation with the manuscript data.

## Experiment inventory

| ID | Experiment | Manuscript output |
|---|---|---|
| 01 | Main single-product comparisons | Tables 3–5, Figure 1 |
| 02 | Calibrated single/dual-source Wasserstein | Table 6 |
| 03 | Equal radius enlargement versus endogenous repair | Table 7 |
| 04 | Statistical versus tuned calibration | Table 8 |
| 05 | Two products with shared storage | Table 9 and associated ordering results |
| 06 | Platform sample size, cost ratio, CV and shift scans | Figures 2–3 |
| 07 | SAA-D mixture-weight sensitivity | Figure 4 |
| 08 | Information quality and selected ordering effects | Figure 5, Table 10 |
| 09 | Relative source reliability | Figure 6 |
| 10 | Demand shape and tail differences | Figure 7 |
| 11 | Retailer sample size, unbiased and biased settings | Figure 8 |

Detailed section mappings, record counts and commands are in `docs/experiment_inventory.csv` and `.md`. Tables 1–2 describe literature/model size rather than simulation output and do not require a dataset here.

## Layout

```text
data/main/                   Shared original-experiment samples and final records
experiments/01_main/          Main calibration, references and entry point
experiments/02_.../           Each supplementary experiment's inputs and entry point
...
experiments/11_.../
src/                         Exact model, sampling, search, statistics and plotting code
examples/minimal_ad.py        One complete published AD instance with a probability-LP check
paper_outputs/                Collected Figures 1--8 and Tables 3--10
docs/                        Experiment mapping, data conventions and provenance
verification/                Checks actually performed during assembly
reproduce.py                 Repository-wide entry point
MANIFEST.sha256.json          Checksums of immutable package files
```

The original main, sensitivity and information-quality experiments share samples and calibrated parameters. Their files are stored once under `data/main/`; experiment-specific filters are explicit in the code and configuration. Every other module contains its own sample and configuration folders. `reference/` contains manuscript values used to check a reconstruction, not inputs to an optimization or parameter search. Generated `outputs/` folders can be deleted and recreated.

For a quick inspection without running code, open `paper_outputs/`: its figures are supplied in PNG/PDF/SVG and its tables in full-precision CSV. `paper_outputs/source_map.json` identifies the report output that generated each file.

## Definitions and scope

- SAA-D always denotes the calibrated source-mixture model in the formal comparisons. The weight scan intentionally includes other weights, including the original 0.60, to reproduce Figure 4.
- AD/AM parameters are frozen separately for the experiments in which they were calibrated. The controlled repair experiment retains its prescribed radius configuration; it must not silently inherit the main experiment's later parameters.
- The normal target in the original main experiments is conditioned on nonnegative demand, with no upper truncation. Lognormal target costs include the upper tail. The robust model has the recorded finite instance-specific endpoint. The bounded supplementary experiments use the same conditional support `[0,200]` for sampling and cost evaluation. See `docs/data_conventions.md`.
- The online comparator increases each radius by `0.55 * conflict_gap` and solves a hard intersection without relaxation variables. The independently tuned online method is not part of this package.
- Costs are expected costs under the specified target distribution. Regret is a ratio unless a table or figure explicitly multiplies it by 100. Paired confidence intervals follow each experiment's saved stratification and seeds.

## Verification and provenance

`verification/assembly_report.json` distinguishes complete replays, representative optimization checks, report regeneration and searches that were not fully rerun during packaging. The package does not claim that all full calibration searches were repeated during assembly. Each retained search has an executable entry point and its final samples, candidates, scores and selected parameters are included.

Source paths in `provenance.json` files are archive-relative audit descriptions. They are not runtime dependencies. Neither the manuscript, response letter, annotations nor discarded experiments are needed to run this package. The SHA-256 manifest excludes regenerated `outputs/`, Python caches and itself.

Publication license and final article citation metadata have not yet been specified by the authors.
