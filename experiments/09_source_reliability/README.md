# Figure 6: relative source reliability

Three source environments are calibrated separately: A (platform more reliable), B (retailer more reliable), C (equal-magnitude, same-direction shifts). Both demand families (conditional normal and lognormal), shift intensities 0.15/0.30/0.45 and both directions are pooled within an environment. Parent target mean/standard deviation are 50/20, N_P=15, N_R=10 and alpha=0.6. Source coefficient tuples (a_P,a_R,b_P,b_R) are A=(0.25,1,0.20,0.50), B=(1,0.25,0.50,0.20), C=(0.625,0.625,0.35,0.35), with means `50*(1-a*d*theta)` and standard deviations `20*(1+b*theta)` before conditioning.

There are 600 calibration and 1,200 test instances per environment: 1,800 calibration and 3,600 test instances overall, with 18,000 final model records. SAA-D platform weights are A=1.00, B=0.00 and C=0.54. Broad environment knowledge is assumed before calibration. Parameters are not selected from test outcomes.

The seed is 20261112 with SeedSequence `[seed,13,purpose,cell_index,trial,source]`: purpose 2 for calibration and 8 for testing. The exact category-conditioned original search includes Sobol/global and focused candidates, prescribed anchors, coarse screening, full-set reevaluation and local refinement. `calibration/anchors` contains only parameter inputs required to reproduce that original search, not additional test results.

## Commands
Run from the repository root (replace the module path below as appropriate):

```bash
python experiments/09_source_reliability/run.py report
python experiments/09_source_reliability/run.py verify
python experiments/09_source_reliability/run.py smoke
python experiments/09_source_reliability/run.py evaluate
python experiments/09_source_reliability/run.py calibrate --prepare-only
python experiments/09_source_reliability/run.py calibrate --workers 4
python experiments/09_source_reliability/run.py generate
```

- `report`: rebuild summaries, paired intervals, and the manuscript figure from the archived final results. It verifies every plotted value against `reference/figure_data.csv`.
- `verify`: regenerate every calibration/test observation from its recorded seed coordinates, check support and sample hashes, check calibration/test separation, and independently recompute target costs and regrets for every saved decision.
- `smoke`: solve the first test instance in every experimental cell (and every retailer sample size where relevant), for all five models, and compare with the archived results. For one small example use `smoke --limit 1`.
- `evaluate`: solve all test instances with `calibration/frozen_parameters.json`; `--limit N` permits a small replay. The archived results are never overwritten.
- `calibrate --prepare-only`: validate calibration samples and initialize the original search metadata without optimizing candidates. Full `calibrate` reruns the original search and writes fresh parameters under `outputs`; it does not replace the manuscript parameters.
- `generate`: regenerate observations from the archived experimental identifiers and deterministic seed coordinates, saving new JSONL files under `outputs`.

All regenerated artifacts are written to `outputs/`. A complete calibration is substantially more expensive than a report or smoke run.

## Contents and conventions

- `data/`: exact final calibration/test samples, plus distribution diagnostics.
- `calibration/frozen_parameters.json`: executable final parameters; `source_selected_parameters.json` retains original provenance.
- `calibration/archive/`: candidate score summaries, selected candidates, original search metadata and failure records. Internal historical label `WSAA_D` means the calibrated SAA-D displayed in the manuscript. The obsolete fixed-weight SAA-D is excluded from the final results.
- `results/results.csv`: only AD, AM, DRO-S, calibrated SAA-D and SAA-S from the current manuscript.
- `reference/`: the approved manuscript image and its full-precision plotting values.
- `provenance.json`: original archive-relative source paths and SHA-256 values. These are provenance descriptions, not executable dependencies.

`cost` is target-law expected cost, `regret=(cost-oracle_cost)/oracle_cost`, `q` is the order quantity, and `robust_cost` is the optimized model objective. `selected_robust_cost` is the objective after choosing the smallest order within `1e-8 + 1e-10*abs(optimum)` of optimality. `diagnostics` records radii, conflict gaps, weights and repair budgets. Runtime and numerical-retry fields are retained when present.

All source and target laws here are conditioned on [0,200]. The common unit-cost total is 4. Kolmogorov radius multipliers use `sqrt(log((N+1)/delta)/(2*N))`, with delta=0.025 for AD and delta=0.05 for AM/DRO-S. AD parameter order is `[lambda_P, lambda_R, rho_P/rho_R, kappa]`; its budget is `kappa*min(rho_P,1)*max(KS-epsilon_P-epsilon_R,0)`. AM uses `[lambda_R, mean_width_multiplier]`, weights (0.5,1) and budget multiplier 1. SAA-D uses platform mass omega, allocated equally within each source.

The solver implementation in `src/robustness` preserves the exact finite LP blocks and the original numerical/decision-selection rule. The checked runtime used NumPy 2.4.4, SciPy 1.15.3, pandas 2.2.3 and Matplotlib 3.10.3. SciPy's bundled internal HiGHS API is used; the repository environment should therefore retain the tested SciPy version.

## Statistics and verification

The report uses 10,000 bootstrap replicates, stratified by the original simulation cell. Comparisons are paired by information instance; mean cost differences are model minus reference. The original deterministic bootstrap seed rule is retained. The two-sided sign-test p-values are descriptive and unadjusted. Figure bars/lines show means, without uncertainty bands.

The checked local replay passed `verify`, `smoke`, `report`, and `calibrate --prepare-only`. Full calibration was not rerun during packaging. The archived candidate scores and final frozen parameters are supplied for that reason. Numerical replay tolerances are 1e-5 for decisions and objectives; figure values are checked to 1e-8 percentage points. Files in `outputs` document the checks already performed.
