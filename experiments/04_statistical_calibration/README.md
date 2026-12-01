# Statistical and tuned radii under common bounded support (Table 8)

This module contains the final 800 information instances and 4,000 decisions used in Section 4.3.2. All source and target laws are conditional on `[0,200]`. Normal and lognormal parent mean/standard deviation are `(50,20)`; each family has 200 zero-shift and 200 shifted instances with balanced directions. Costs are `(1.6,2.4)` and source sample sizes are 15 and 10.

## Configurations

- Tuned AD: radius multipliers `(0.08,0.32)`, repair weights `(3,1)`, budget multiplier `1.1`.
- Tuned AM: retailer radius multiplier `0.21`, platform t-interval multiplier `0.75`, mean-repair weights `(0.5,1)`, budget multiplier `1.0`.
- Statistical AD: each radius is its scenario-specific source CDF bias bound plus `sqrt(log(80)/(2*N))`.
- Statistical AM: the retailer uses the same statistical radius; the platform mean half-width is its mean-bias bound plus `200*sqrt(log(80)/30)`.
- SAA-D: platform mixture weight `0.89`, selected on 800 independent calibration instances.

Within each model, statistical and tuned configurations use the same repair weights and budget multiplier. Budgets are recalculated from each configuration's own radii. Exact biases and upward-rounded bounds for each family/shift/direction are in `config/source_bias_bounds.csv`; unbiased bounds are zero. CDF radii are capped at one, which leaves the Kolmogorov ball unchanged.

Table 8 uses separate fixed conflict cohorts: 717 instances for AD and 46 for AM. Every method in a panel is evaluated on that panel's same instances; the statistical model is retained even when originally feasible. The 95% joint coverage statement is unconditional over the source sampling, and the experiment does not estimate a 95% conditional guarantee on these filtered cohorts.

## Commands

From the repository root:

```sh
python experiments/04_statistical_calibration/run.py report
python experiments/04_statistical_calibration/run.py verify
python experiments/04_statistical_calibration/run.py smoke
python experiments/04_statistical_calibration/run.py evaluate
python experiments/04_statistical_calibration/run.py calibrate
python experiments/04_statistical_calibration/run.py generate
```

These commands require NumPy, pandas and SciPy. They respectively reconstruct Table 8 and full subset summaries; verify the complete saved data/cost/conflict records and random-stream reconstruction; rerun representative cases with independent probability-LP checks; rerun all 4,000 decisions; reproduce the 101-weight SAA-D calibration; and regenerate the calibration/test samples. AD/AM parameters were already frozen for this controlled comparison and are not recalibrated here.

All generated files go to `outputs/`, or to `--output PATH`. The frozen samples, final results and configurations remain unchanged.

## Contents

- `data/`: raw test and calibration samples, each containing 20,000 observations, and one complete example.
- `config/`: frozen settings, exact/rounded bias bounds and expected paper table values.
- `results/trial_results.csv`: one record per instance/method, with methods `AD_Tuned`, `AD_Stat`, `AM_Tuned`, `AM_Stat`, `SAA-D`. The common SAA-D records are stored once.
- `results/calibration_scores.csv`: archived final SAA-D calibration scores.
- `results/example_results.csv`: decisions for the example samples.
- `verification/`: assembly-time checks.
- `provenance.json`: source hashes and any extraction/renaming applied. Original absolute paths are metadata, never runtime dependencies.

`report` recreates all eight published rows, plus full-population/conflict/nonconflict summaries and paired statistics. Ratios in the raw records become percentages in `paper_table.csv`. Additional paired intervals use deterministic, direction-stratified 10,000-replicate resampling; their seed keys are recorded by the public code. No between-panel inference compares AD and AM averages from different conflict cohorts.

The exact continuous-support node LPs and the original lexicographic order selection rule are included under `src/conflicts`. The finite model nodes include zero, 200, and the relevant empirical CDF jumps. `smoke` checks both primal/dual agreement and agreement with the frozen published decisions.

中文说明：本模块对应当前正文表8，AD和AM分别使用717及46组共同冲突实例，同时保留全部800组结果。SAA-D使用0.89最终校准权重；统计半径和调优半径共享各自模型的修复规则，输出另存，不覆盖正式结果。
