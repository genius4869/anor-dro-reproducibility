# Data and numerical conventions

## Model names

The manuscript labels are AD, AM, SAA-S, SAA-D, DRO-S, W-S, W-D and Online. Original CSV keys are retained where needed to reproduce ordering and bootstrap seeds:

| CSV key | Manuscript label |
|---|---|
| `DRO_AD`, `AD` | AD (MP-AD in the two-product experiment) |
| `DRO_AM`, `AM` | AM (MP-AM in the two-product experiment) |
| `SAA_S` | SAA-S |
| `SAA-D`, `SAA_D`, calibration-only `WSAA_D` | Calibrated SAA-D |
| `DRO_S` | DRO-S |
| `DRO_W`, `W-Single` | Calibrated single-source Wasserstein, W-S |
| `W-Dual` | Dual-source Wasserstein, W-D |
| `Online_Equal`, `ONLINE_SHARED` | Prescribed equal radius enlargement |

These are naming aliases, not additional models. Figure 4 includes the complete SAA-D weight curve as the declared sensitivity analysis.

## Main/shared data

`data/main/final_results.csv.gz` contains only the adopted conditions and current result fields. It excludes the superseded stand-alone `main` experiment: the manuscript's main comparison uses the `cost_ratio` conditions at alpha 0.4, 0.5 and 0.6. It also excludes abandoned parameter scans. The retained budget scan uses kappa 1.0, 1.2 and 1.3, as quoted in Table 10.

`conditions.json` and `budget_conditions.json` define the condition IDs. The per-condition `test_*.npz` files contain complete two-dimensional `platform` and `retailer` arrays: row = trial, column = observation. Validation and confirmation arrays are independent inputs for SAA-D calibration. `seeds.csv` records their original stream identifiers. Main DRO radius calibration has its own coarse/fine arrays under `experiments/01_main/calibration/samples/`.

| Field | Meaning |
|---|---|
| `instance_id` / `condition_id` / `trial` | Unique information instance, experimental cell, zero-based sample row |
| `distribution`, `std`, `cv` | Parent target family and dispersion, before normal conditioning |
| `alpha`, `h`, `s` | Critical ratio and overage/underage costs; h+s=4 in single-product main experiments |
| `y` / `q` | Selected order quantity |
| `obj` / `cost` | Target-law expected cost of that order |
| `true_y`, `true_obj` / `oracle_cost` | Target-law optimum using the same decision constraints |
| `regret` | `(cost - oracle_cost) / oracle_cost` |
| `delta_y` | Absolute order error divided by the target optimal order |
| `robust_obj` / `robust_cost` | Primary optimized worst-case model objective |
| `selected_robust_obj` / `selected_robust_cost` | Model objective at the selected solution within the objective tolerance |
| `support_upper` / `upper` | Finite ambiguity-support endpoint for that instance |
| `gamma` | Endogenous repair budget, under the experiment's frozen rule |
| `omega` | Platform probability mass in calibrated SAA-D |
| `status`, `error`, diagnostics | Solver outcome and any numerical checks retained from the final evaluation |

Some diagnostic columns are absent for empirical methods or are blank when that certificate was not requested. Blank diagnostics must not be interpreted as failed optimization. All retained formal final decisions have successful solver status.

## Target laws and support

For the original main/sensitivity/quality experiments and the original-data repair comparison, normal observations are sampled from a parent normal conditional on D>=0. Lognormal observations are unbounded above. Uniform observations use the specified finite support. Target expected costs integrate the corresponding target law, including its upper tail. The ambiguity model endpoint is `max(200, max(platform), max(retailer))`; observed values above 200 are retained. This is recorded as a modeling support convention, not an upper truncation of the simulation law.

The statistical-radius comparison, two-product experiment, source-reliability experiment, shape experiment and retailer-sample experiment use conditional bounded demand on `[0,200]`. Sampling, target moments, expected costs and target-optimal decisions use the same conditional law. Parent parameters are not necessarily the conditional moments. The two products have different parents and cost parameters; their target optimum uses the same shared storage constraint as the compared policies.

## Calibration and selection

Calibration and testing are separate. Main AD/AM/DRO-S use their coarse/fine calibration arrays; SAA-D uses validation then independent confirmation and the grid 0.00 to 1.00. The SAA-D score averages conditions within family, then families equally. Each sensitivity group has the frozen grouping listed in its README. Formal test samples never select the weight.

For exact optimization, the primary objective is minimized first. The minimum order is selected within objective tolerance `1e-8 + 1e-10*abs(V)`. For the two-product LP this is lexicographic in product 1, then product 2. Empirical quantile implementations retain their original deterministic boundary convention. In the original main and sensitivity experiments, SAA-S sorts the distinct retailer values, computes each value's frequency divided by the sample size, cumulatively sums those floating-point masses, and selects the first value whose cumulative mass is at least `s/(s+h)`, without an epsilon adjustment. At an exact empirical quantile boundary, floating-point accumulation can select the upper endpoint of an interval of empirical minimizers. Calibrated SAA-D retains its own recorded weighted-quantile rule (`alpha - 1e-12`). These conventions are replayed to reproduce the saved decisions; they do not change either empirical objective. The AM endpoint fallback solves the unique attainable-boundary distribution when the ordinary dual LP has a numerical failure; it does not change the ambiguity model.

## Statistical comparisons

Confidence intervals are paired, with 10,000 bootstrap draws. Source-direction strata and paired instance IDs are retained. Cross-capacity two-product comparisons resample original information instances with their three capacities together. The main experiment applies Holm correction to 24 predeclared comparisons; Wilcoxon and sign-test adjustments are recorded separately. Most supplementary cell comparisons report effect sizes and paired intervals rather than a new global multiple-testing claim.

The conflict panels use one fixed cohort determined by the specified tuned configuration for all methods. Statistical radii may already be feasible on that cohort. These filtered means do not estimate unconditional coverage probabilities. All-instance and nonconflict records are retained alongside the conflict-panel data.
