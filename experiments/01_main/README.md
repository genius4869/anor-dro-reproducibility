# Main single-product results

This module reproduces Tables 3–5 and Figure 1. It uses the `cost_ratio` experimental cells at alpha 0.4, 0.5 and 0.6: 200 instances per family and cost ratio, hence 1,800 information instances. The five main methods produce 9,000 records; another 1,800 matching W-S decisions support the predeclared 24 paired comparisons. The data are shared with Experiment 06, not independently duplicated.

Uniform targets use `[0,200]`. The normal parent has mean 50 and standard deviation 20, conditioned on nonnegative demand without an upper truncation. The lognormal target has mean 50 and standard deviation 20. Normal/lognormal source shifts have intensity 0.30 with balanced directions. Platform and retailer sample sizes are 15 and 10. `h=4*(1-alpha)` and `s=4*alpha`.

## Commands

```bash
python experiments/01_main/run.py report
python experiments/01_main/run.py verify
python experiments/01_main/run.py smoke
python experiments/01_main/run.py generate
python experiments/01_main/run.py calibrate
python experiments/01_main/run.py calibrate --dro
python experiments/01_main/run.py evaluate
```

`calibrate` alone recomputes SAA-D's independent validation/confirmation scores. `--dro` also reruns the complete main AD/AM/DRO-S search; see `calibration/README.md`. Both write under `outputs/` and preserve the frozen manuscript parameters. The SAA-D calibration pools all seven cost-ratio conditions from Experiment 06, not only the three displayed main ratios. `generate` therefore reconstructs those complete calibration and test streams.

`smoke` resolves the first instance of every family/direction/cost cell for all six methods and checks robust objectives against an independently constructed probability LP. `evaluate` reruns all 10,800 main decisions. `report` reads the archived final decisions and regenerates mean tables, distribution detail, paired inference and Figure 1. The full-precision result tables and the published rounding are retained in the reference/verification files.

## Frozen models

| Model | Parameters |
|---|---|
| AD | CDF radius multipliers 0.10/0.24; repair weights 3/1; kappa 1.1 |
| AM | Retailer radius multiplier 0.20; platform mean-width multiplier 0.75; weights 0.5/1; kappa 1 |
| DRO-S | Retailer CDF radius multiplier 0.25 |
| SAA-D | Platform mixture weight 0.90 |
| SAA-S | Retailer empirical distribution |
| W-S | Final exact bounded-support Wasserstein LP, retailer radius zero, shared with Experiment 02 |

CDF radii use `sqrt(log((N+1)/delta)/(2*N))`, with delta 0.025 per AD source and 0.05 for AM/DRO-S. AM's half-width is its multiplier times `t(0.975,N_P-1)*sample_sd/sqrt(N_P)`.

## Inputs and statistics

- `../../data/main/final_results.csv.gz`: the current final records; select the cost-ratio cells at 0.4/0.5/0.6.
- `../../data/main/samples/`: full test/validation/confirmation arrays.
- `../../data/main/frozen_dro_parameters.json`, `frozen_saa_weights.json`: executable frozen configurations.
- `calibration/`: complete coarse/fine DRO search candidates, scores, samples and selected-candidate decisions.
- `reference/`: full-precision reference tables for verification.

Intervals use 10,000 paired bootstrap draws stratified by original condition, with seed `SeedSequence([20261118,int(alpha*100)])`. AD and AM are each compared with SAA-D, SAA-S, DRO-S and W-S at the three cost ratios. Wilcoxon and sign-test p-values are separately Holm-adjusted across 24 comparisons. Wins/ties/losses use cost tolerance `1e-7+1e-9*max(abs(cost_A),abs(cost_B))`.

During package assembly, the main table's legacy W-S records were aligned with the final exact radius-zero records in Experiment 02. The main five-method tables, win/tie/loss counts and inferential conclusions are unchanged; the maximum mean regret/interval change is below 6.4e-8 in ratio units. The audit is `verification/wsingle_source_alignment.json`. No manuscript or original archived file was edited.
