# Information quality and selected ordering effects

This module reproduces Figure 5 and Table 10. The information-quality experiment has 16 platform/retailer noise combinations, with 400 instances each: 6,400 instances and 32,000 records for AD, AM, DRO-S, SAA-D and SAA-S. The figure displays the adopted four-model comparisons. Platform noise levels are 0.05/0.10/0.20/0.30 and retailer noise levels are 0.10/0.20/0.35/0.50.

For each instance and source, a uniform shock in `[-1,1]` multiplies the target parent mean by `1 + mean_width*shock`, and a separate shock multiplies the parent standard deviation by `1 + sd_width*shock`. Platform widths are `(noise,2*noise)` and retailer widths `(noise,2.5*noise)`. Complete source arrays and seeds preserve the original draw order. The target family, evaluation cost and finite ambiguity-support conventions follow Experiment 01.

The fixed main AD/AM/DRO-S configurations are reused. SAA-D's weight 0.70 is independently calibrated across the information-quality grid.

```bash
python experiments/08_information_quality/run.py report
python experiments/08_information_quality/run.py verify
python experiments/08_information_quality/run.py smoke
python experiments/08_information_quality/run.py generate
python experiments/08_information_quality/run.py calibrate
python experiments/08_information_quality/run.py evaluate
```

The archived input files are shared under `../../data/main/`. `report` regenerates the Figure 5 heatmaps/curves and Table 10's selected ordering summaries. Positive difference in the benefit panels means AD has lower regret. The report also retains full noise-cell means.

## Table 10 sources

- Platform sample size 10 and 30: mean absolute order error, using Experiment 06.
- Budget multipliers 1.0,1.2,1.3: mean order for AD and AM, 600 instances per model and multiplier. These are 3,600 saved model-specific instances. The original random seeds depend on parameter/model identifiers, so different budget values are not paired samples.
- Shift zero and shift 0.45 in each direction: mean order, using Experiment 06.

The budget samples are listed in `budget_conditions.json` and saved in the same `samples/` directory. Only the budget levels actually quoted in Table 10 are retained. `calibrate` repeats the SAA-D information-quality search; budget multipliers are a prescribed sensitivity scan rather than new selected hyperparameters.
