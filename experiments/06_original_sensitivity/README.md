# Original sensitivity analyses

This module reproduces Figures 2–3 and provides the sample-size/shift ordering records used in Table 10. All formal SAA-D comparisons use the independently calibrated weights below.

| Scan | Levels | Instances per level | SAA-D platform weight |
|---|---|---:|---|
| Platform sample size | 10,15,20,25,30 | 600 | 0.76,0.82,0.91,1.00,1.00 |
| Critical ratio alpha | 0.2,0.3,0.4,0.5,0.6,0.7,0.8 | 600 | 0.90, shared across the scan |
| Parent coefficient of variation | 0.2,0.3,0.4,0.5,0.6,0.8 | 600 | 0.90, shared across the scan |
| Shift strength theta | 0,0.15,0.30,0.45 | 400 | 1.00, shared across the scan |

The first three scans use uniform, nonnegative normal and lognormal targets. The shift scan uses normal and lognormal targets. Other parameters follow Experiment 01. All scans retain the main AD/AM/DRO-S frozen parameters. The saved condition definitions, exact sample arrays, seeds and scores are in `../../data/main/`.

```bash
python experiments/06_original_sensitivity/run.py report
python experiments/06_original_sensitivity/run.py verify
python experiments/06_original_sensitivity/run.py smoke
python experiments/06_original_sensitivity/run.py generate
python experiments/06_original_sensitivity/run.py calibrate
python experiments/06_original_sensitivity/run.py evaluate
```

`report` regenerates the two figures, per-family/full summaries and paired comparisons. Lines show mean regret, and bars show the 25th–75th percentiles of instance regret; the bars are not confidence intervals for a mean. `calibrate` repeats SAA-D calibration from the saved validation and confirmation streams. The DRO search is run once via Experiment 01, not independently retuned at each plotted value. `smoke` resolves the first instance per condition. All outputs are separate from frozen inputs.

There are 12,400 information instances across these scans. The three main cost-ratio groups are the same data as Experiment 01. Their W-S rows are retained only to support the main paired comparisons; W-S is not added as a new curve to these sensitivity figures.
