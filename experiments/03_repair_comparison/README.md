# Equal radius enlargement versus endogenous repair (Table 7)

This module contains the final 800 information instances and 2,400 decisions used in Section 4.3.1, including the corrected nonnegative target cost and calibrated SAA-D. The table uses the same 734 conflicting instances for every method. All instances remain available in `results/trial_results.csv`.

## Methods and frozen settings

- AD: platform/retailer radius multipliers `(0.08, 0.32)`, repair weights `(3, 1)`, and budget `1.1 * Delta`.
- Online: increase each radius by `0.55 * Delta`, then solve the hard intersection LP. This LP has no relaxation variables or repair-budget constraint. The `repair_budget` diagnostic records the total radius increment, not a constraint in this comparator.
- SAA-D: platform mixture weight `0.82`, selected from 101 weights on 800 independent calibration instances.

`Delta = max(K(F_P,F_R) - epsilon_P - epsilon_R, 0)`; the common conflict tolerance is `1e-10`. Sample sizes are 15 and 10; costs are `(h,s)=(1.6,2.4)`. Normal observations are sampled conditionally on nonnegative demand; lognormal observations have their natural support. Target costs use these same nonnegative laws with no upper truncation. The robust model's finite upper endpoint is `max(200, maximum source observation)` for each instance. These distinct sampling and optimization-support conventions are recorded explicitly.

The AD parameters are the independently frozen parameters of this controlled comparison. They are intentionally distinct from the subsequently updated main-experiment radii. The `calibrate` command repeats the SAA-D weight calibration; it does not retune AD or the online rule.

## Commands

Run from the repository root with Python, NumPy, pandas and SciPy installed:

```sh
python experiments/03_repair_comparison/run.py report
python experiments/03_repair_comparison/run.py verify
python experiments/03_repair_comparison/run.py smoke
python experiments/03_repair_comparison/run.py evaluate
python experiments/03_repair_comparison/run.py calibrate
python experiments/03_repair_comparison/run.py generate
```

- `report`: rebuild Table 7 and complete all/conflict/nonconflict summaries from the saved final decisions, including 10,000-replicate paired intervals. Published means, cohort sizes and Table 7 interval endpoints are checked.
- `verify`: reconstruct all test/calibration sample streams, check counts and conflict flags, recalculate all costs, and compare closed-form costs with numerical integration.
- `smoke`: solve representative instances from every family/intensity/direction and conflict setting, compare decisions with the frozen results, and check the robust objectives against independent probability LPs.
- `evaluate`: solve all 800 saved test instances using the frozen settings and compare all 2,400 results with the archived decisions.
- `calibrate`: recompute the 101 SAA-D candidate scores from the independent saved calibration samples and verify the selected weight.
- `generate`: regenerate both complete sample sets from their original random streams.

All commands write to `outputs/` by default; `--output PATH` selects another destination. Frozen `data/`, `config/`, and `results/` are inputs. `outputs/` may be removed and regenerated. Reference runtimes on the assembly machine are seconds for reporting/smoke and approximately one minute for full evaluation or calibration; hardware and package versions affect runtime.

## Files and interpretation

- `data/test_samples.csv`, `data/calibration_samples.csv`: long-form raw source values, each with instance, family, shift magnitude, direction, source and observation index.
- `data/example_samples.csv`, `results/example_results.csv`: one complete runnable example drawn from the formal data.
- `config/frozen_parameters.json`: all final parameters and the published two-decimal table values.
- `results/trial_results.csv`: final decisions and costs, excluding the superseded SAA-D weight of 0.6.
- `results/calibration_scores.csv`: final 101-weight scores.
- `results/reference_paired_statistics.csv`: current paired statistics for the retained methods, used to verify the published bootstrap intervals.
- `verification/`: checks performed when assembling this package.
- `provenance.json`: original file locations, SHA-256 values and the precise selection/adaptation applied during packaging. Original paths are provenance only and are never used by the runtime.

Method names in machine-readable files are `AD_Tuned`, `Online_Equal`, and `SAA-D`. Regret is stored as a ratio; `paper_table.csv` reports percentages and paired intervals in percentage points. `direction` follows the source formula `mu_P=50*(1-0.25*direction*theta)` and `mu_R=50*(1-direction*theta)`.

Source and target generation, CDF jump nodes and tie-breaking are retained from the original implementation. The primary LP objective is minimized first, then the smallest order is selected within `1e-8 + 1e-10 * abs(optimum)` of that objective.

中文说明：本模块对应当前正文表7，保留全部800组样本，正文共同冲突子集为734组；只含原权重3:1的AD、等量扩张和最新校准SAA-D，不包含中间探索方案。所有复现输出另存，不覆盖正式结果。
