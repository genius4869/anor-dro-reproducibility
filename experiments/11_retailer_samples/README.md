# Figure 8: retailer sample size

N_P=15 is fixed and N_R is 10, 20, 50 or 100. Target/source families are conditional normal and lognormal on [0,200], target parent mean/standard deviation are 50/20, alpha=0.6, and theta is 0 or 0.30. Biased source parameters follow the original platform-favored mean/scale shifts with balanced signs.

There are 400 independent calibration base instances and 800 test base instances. Each base instance uses the same platform observations and prefixes of the same 100 retailer observations. The saved files contain 1,600 calibration and 3,200 test sample-size rows; the five-model results contain 16,000 records. Each N_R is calibrated separately, pooling both families and bias settings. SAA-D platform weights are 0.81, 0.79, 0.82 and 0.79 for the four sizes.

The seed is 20261115 with SeedSequence `[seed,14,split,cell_index,trial,source]`, split=1 for calibration and 2 for testing. The original search uses sample-size-specific radius parameterization and prescribed Sobol/grid, screening, full reevaluation and local refinements. Statistics are reported separately by N_R. The figure uses distinct labeled y-scales for unbiased and biased panels; it preserves the physical spacing of the sample sizes.

## Commands
Run from the repository root (replace the module path below as appropriate):

```bash
python experiments/11_retailer_samples/run.py report
python experiments/11_retailer_samples/run.py verify
python experiments/11_retailer_samples/run.py smoke
python experiments/11_retailer_samples/run.py evaluate
python experiments/11_retailer_samples/run.py calibrate --prepare-only
python experiments/11_retailer_samples/run.py calibrate --workers 4
python experiments/11_retailer_samples/run.py generate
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
