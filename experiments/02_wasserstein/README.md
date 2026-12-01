# Calibrated single-source and dual-source Wasserstein benchmarks

This module reproduces Section 4.2.2, Table 6 and the associated paired comparisons in the current manuscript. The archived comparison contains 1,800 information instances and 5,400 AD/W-S/W-D decisions. The 1,800 matching AM decisions from the current main experiment are included to reproduce all four columns of Table 6.

Display names `W-S` and `W-D` correspond to CSV keys `W-Single` and `W-Dual`. The exact finite LPs, numerical tie handling and independent transport checks are in `src/wasserstein/`.

## Commands

Run from the repository root:

```bash
python experiments/02_wasserstein/run.py report
python experiments/02_wasserstein/run.py verify
python experiments/02_wasserstein/run.py smoke
python experiments/02_wasserstein/run.py search
python experiments/02_wasserstein/run.py evaluate --workers 4
python experiments/02_wasserstein/run.py calibrate --workers 4
```

- `report`: regenerate Table 6 and the original paired statistics from saved final data, then check them against the manuscript reference.
- `verify`: reconstruct all saved observations from their recorded seeds, verify support and target costs, and compare selected robust objectives with independent probability/transport LPs.
- `smoke`: solve the first instance of each of the 15 test conditions for all four displayed models, yielding 60 decisions, and compare with the archives.
- `search`: export the initial radius candidates and search configuration without solving.
- `evaluate`: solve all 1,800 test instances with four models and check against the 7,200 archived decisions.
- `calibrate`: run the complete original Wasserstein radius search, including independent confirmation. AD and AM use the main experiment's frozen configurations; their calibration belongs to that experiment.

New outputs are written to `outputs/`, or the directory supplied by `--output PATH`. The archived input folders cannot be used as output directories. Full Wasserstein recalibration can be expensive. Its output configuration is `PATH/calibration/frozen_parameters.json`; use it with `evaluate --parameters PATH/calibration/frozen_parameters.json`. A new calibration does not replace the manuscript's frozen configuration.

## Data, target law and ambiguity support

There are 3,000 validation instances, 1,500 independent confirmation instances and 1,800 test instances. Each instance has 15 platform and 10 retailer observations. The cost ratios are 0.4, 0.5 and 0.6, with total overage plus underage cost 4. Uniform demand is unbiased; normal and lognormal demand use shift strength 0.30 with balanced directions. Validation and confirmation sets give equal weight to each cost-ratio-by-distribution cell when scoring candidates.

The target normal law is `N(50,20^2)` conditioned on nonnegative demand, without upper truncation. Lognormal demand has untruncated mean 50 and standard deviation 20. Uniform demand is on `[0,200]`. Normal source observations use the original rejection sampler. Source shifts follow the manuscript formula, and all recorded observations are retained.

The ambiguity support endpoint for every method is `max(200, max(platform), max(retailer))` for that instance. This finite optimization support differs from the target normal/lognormal upper tail used to evaluate actual cost. `data/data_metadata.json` records every instance and random seed; the three NPZ files contain complete samples. `experiment_data.py::reconstruct` reproduces them from the recorded seeds without requiring other local projects.

## Frozen parameters

| Model | Configuration |
|---|---|
| AD | Main-experiment platform/retailer CDF radius multipliers `(0.10,0.24)`; repair weights `(3,1)`; budget multiplier `1.1` |
| AM | Main-experiment retailer CDF radius multiplier `0.20`, mean-width multiplier `0.75`; repair weights `(0.5,1)`; budget multiplier `1` |
| W-S | Retailer Wasserstein radius `0` |
| W-D | Platform/retailer Wasserstein radii `(0.79327564,0.68508171)`; repair weights `(3,1)`; budget multiplier `1.1` |

Wasserstein radii are in demand units, and are calibrated separately from the Kolmogorov radii. W-D uses both empirical sources. Its conflict gap is the empirical 1-Wasserstein distance minus the two radii, truncated at zero. The budget is `1.1*min(3,1)*gap`.

All decision solvers first minimize the robust objective and then minimize the order quantity within tolerance `1e-8+1e-10*abs(optimum)`. The original dual-source solver retry without presolve is retained. AM retains the original exact boundary-distribution fallback for a numerical failure on the minimum-repair boundary. No commercial solver is required.

## Radius search

W-S starts with 18 radii on `[0,300]`. W-D starts with an 81-point Cartesian grid and 64 log-scaled Sobol points, using Sobol seed `20261116`. Coarse evaluation uses the first 20 trials of each validation condition (300 instances). The best eight candidates are reevaluated on all 3,000 validation instances. The two current leaders generate local offsets `{-1,0,1}` with successive steps `5,1,0.2,0.05`. The best five validation candidates are then evaluated on the independent 1,500-instance confirmation set. Minimum confirmation mean regret selects the configuration, with lexicographic parameters for score differences within `1e-10`.

`calibration/candidate_scores.csv` retains all 248 saved current-score records; `candidate_group_scores.csv` retains cell-level scores, and the selection JSON files record the confirmation finalists. Saved failure records remain included. Full new search evaluations save their candidate-level decisions in the chosen output directory.

## Statistics and manuscript checks

Paired confidence intervals use 10,000 bootstrap draws stratified by cost ratio, demand family and shift direction, with the original seed convention based on `20261116`. The independent sampling unit is the original information instance. The two overall sign tests, AD versus W-S and AD versus W-D, receive Holm adjustment. Pairwise cost differences are AD minus its comparator, so negative values favor AD.

The package preparation checks reproduce all 16 numbers in Table 6 and all 32 saved paired-comparison rows. The overall AD versus W-D difference is `-0.3866`, with interval `[-0.5072,-0.2706]`; AD wins 980 of 1,800 cases. The lognormal interval is `[-0.2220,-0.0088]`. These are the final manuscript values.

## Files and verification scope

- `data/`: complete observations, condition metadata and generator seeds.
- `configs/frozen_parameters.json`: adopted configurations and search settings.
- `calibration/`: current candidate scores, group scores, selection records and failures.
- `results/test_results.csv`: adopted 5,400 AD/W-S/W-D decisions and diagnostics, with historical comparison fields removed.
- `results/am_results.csv`: the matching 1,800 adopted main-experiment AM decisions.
- `reference/`: final comparison summaries and relevant manuscript subsection.
- `outputs/`: regenerated tables, solver checks and new run results.
- `provenance.json`: original relative paths, source SHA-256 values and adaptations.

All 6,300 stored information samples were reconstructed exactly. The 60 smoke decisions and 27 independent probability/transport checks passed. Full radius search and all 7,200 formal decisions were not rerun solely for packaging; their complete executable entry points and archived inputs/results are provided. The two frozen Wasserstein configurations are also checked on their complete independent confirmation sets.
