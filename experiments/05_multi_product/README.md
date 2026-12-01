# Two products with shared storage

This module reproduces Section 4.4, Table 9 and its adjacent discussion in the current manuscript. It contains only the five adopted methods: MP-AD, MP-AM, MP-SAA-D, MP-DRO-S and Online-Shared. Internal CSV keys are `AD`, `AM`, `SAA_D`, `DRO_S` and `ONLINE_SHARED`.

## Run from the repository root

```bash
python experiments/05_multi_product/run.py report
python experiments/05_multi_product/run.py verify
python experiments/05_multi_product/run.py smoke
python experiments/05_multi_product/run.py evaluate --workers 4
python experiments/05_multi_product/run.py calibrate --workers 4
```

`report` reads the archived results and regenerates Table 9, full cost/order summaries and paired statistics. `verify` checks the saved samples against deterministic generation, analytic costs against numerical integration, the robust decision LP against independent probability and cutting-plane models, the weighted empirical solution against an independent LP, and the redundant-capacity limit. `smoke` resolves the first test instance in each information setting at all three capacities, giving 60 decisions. `evaluate` resolves all 12,000 decisions using the frozen manuscript parameters. `calibrate` reruns the original radius searches and the product-specific SAA-D weight grid using calibration data only.

Outputs go to `outputs/`. Archived `data/`, `results/`, `reference/`, `configs/` and `calibration/` are never overwritten. Select another directory with `--output PATH`. To evaluate newly calibrated parameters, pass `--parameters PATH/recalibrated_parameters.json`. To report newly evaluated data, pass `--input-results PATH/evaluated_results.csv`. The report deliberately checks against the adopted manuscript values, so alternative parameters can fail that comparison.

One model can be recalibrated with `calibrate --models SAA_D` (or `AD`, `AM`, `DRO_S`). The unselected models retain their archived parameters in the generated configuration. Online-Shared uses AD's calibrated radii and has no separate calibration.

## Experiment

The demand laws are the normal parent with mean 50 and standard deviation 20 and the lognormal parent with mean 80 and standard deviation 30, both conditioned on `[0,200]`. Their overage/underage costs are `(1.6,2.4)` and `(2,6)`. Storage requirements are 1 and 1.5. Both products have 15 platform and 10 retailer observations. Capacities are 100, 160 and 500. The last capacity is redundant.

Settings A, B, C and D use product shift strengths `(0,0)`, `(0,0.30)`, `(0.30,0)` and `(0.30,0.30)`. Every setting has 100 calibration and 200 test instances. Shift directions are balanced; the same test information is reused across capacities. Independent random-number substreams are derived from seed `20261111`. The exact construction is `src/multiproduct/r12_core.py::make_instances`. Saved JSON files contain complete samples and identifiers; CSV files are their long-format equivalents.

## Frozen configurations

The CDF radius base is `sqrt(log((N+1)/delta)/(2*N))`. AD uses delta 0.025 for each source. AM and DRO-S use delta 0.05 for the retailer. AM's mean half-width is its multiplier times `t(0.975,14)*sample_sd/sqrt(15)`.

| Model | Product 1 | Product 2 | Fixed repair setting |
|---|---|---|---|
| AD, platform/retailer radius multipliers | 0.17, 0.51 | 0.08, 0.37 | Weights 3:1; minimum budget times 1.1 |
| AM, retailer radius/mean-width multipliers | 0.196222979779, 1.349059932493 | 0.155268037011, 0.270223926939 | Weights 0.5:1; minimum budget times 1 |
| DRO-S, retailer radius multiplier | 0.071557622057 | 0.098575349732 | None |
| SAA-D, platform mixture weight | 0.76 | 0.87 | None |

Each platform observation in SAA-D has probability `omega_j/15` and each retailer observation `(1-omega_j)/10`. Online-Shared increases each product's two AD baseline radii by `0.55*gap_j`, then solves a hard intersection with no repair variables or budget.

Radius calibration uses 128 Sobol candidates, boundary corners and the original starting point. The balanced 160-instance coarse subset selects ten candidates for reevaluation on all 400 calibration instances; the best three initialize coordinate refinement. Each scale permits two sweeps. Radius multiplier increments are 0.05 then 0.01, and AM mean-width increments 0.25 then 0.05. All archived candidate scores, cell-level scores, search traces and failure records are included. SAA-D uses the Cartesian grid `{0,0.01,...,1}^2`, producing 10,201 candidates. All models minimize equal-weight mean population regret across the four settings and three capacities. Near-ties within `1e-10` use lexicographic parameters. The original search is a finite search, not a claim of continuous global optimality.

## Solver and statistics

The primary robust/empirical objective is minimized first. Orders are then minimized in order `q1`, `q2` within objective tolerance `1e-8+1e-10*abs(optimum)`. The original HiGHS retry options and boundary treatment are retained. The direct solver interface requires the pinned SciPy 1.15.3 version; no commercial solver is needed. SAA-D uses the original exact piecewise-linear reduction and is cross-checked against an independent LP.

Regret uses the true optimum under the same capacity and conditional demand laws. Paired intervals use 10,000 stratified bootstrap draws. When combining capacities, costs are first averaged within each original information instance, preserving the correct independent sampling unit. The AD conflict subset is fixed from AD baseline radii and has 729 instances. Each method is compared on that same subset.

`configs/saa_bootstrap_seeds.json` preserves the draw seeds of the final calibrated SAA-D analysis. The robust/online comparisons retain their original hashed seed convention. `paired_comparisons.csv` reports two-sided raw sign-test p-values; Table 9 and its discussion use the displayed effect estimates and intervals. These output p-values are not presented as a newly adjusted confirmatory test family.

## Files and verification scope

- `data/`: complete calibration/test samples, law parameters and capacity-dependent true optima.
- `configs/`: frozen parameters, empirical weights and bootstrap seeds.
- `calibration/`: adopted radius-search records and all empirical-weight candidate scores.
- `results/results.csv`: final 12,000 archived decisions, including diagnostics and original solver timings.
- `reference/`: adopted summary/paired files and the relevant manuscript subsection for numeric checks.
- `outputs/`: regenerated results and verification certificates.
- `provenance.json`: source paths relative to the original local materials, SHA-256 hashes and adaptations.

The package preparation checks reproduce saved samples, all 60 smoke decisions, all 60 cells in Table 9, all three quoted paired intervals and three quoted order pairs. They also independently check 48 probability LPs, 24 cutting-plane problems, 12 weighted empirical LPs and 16 redundant-capacity cases. All 10,201 SAA-D candidates were additionally rescored on the full 400-instance calibration set; their scores match the archive exactly and select `(0.76,0.87)`. Full radius recalibration is intentionally a separate potentially lengthy operation; it was not rerun merely to package the materials. The archived full formal results remain the manuscript reference.
