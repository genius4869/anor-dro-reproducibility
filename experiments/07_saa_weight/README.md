# SAA-D source-mixture weight

This module reproduces Figure 4 from the same 1,800 information instances used in Experiment 01. It evaluates platform mixture weights `0.00,0.01,...,1.00` on each instance, giving 181,800 empirical decisions and 303 cost-ratio/weight averages. This is a descriptive test-set sensitivity curve. The formal weight 0.90 is selected using independent calibration data and is not selected from this curve.

Every platform observation receives probability `omega/15`; every retailer observation receives `(1-omega)/10`. The deterministic weighted quantile uses stable sorting and the recorded cumulative-probability tolerance. Target costs retain the lower-truncated normal and unbounded lognormal conventions of Experiment 01. The horizontal AD lines use its current frozen radius configuration.

```bash
python experiments/07_saa_weight/run.py report
python experiments/07_saa_weight/run.py verify
python experiments/07_saa_weight/run.py smoke
python experiments/07_saa_weight/run.py calibrate
```

`report` recomputes every weight from saved source arrays and writes PNG/PDF/SVG, the 303-row full-precision curve and condition-level detail. `verify` compares the reconstructed curve against the manuscript reference. `calibrate` repeats the independent cost-ratio-group SAA-D search. `smoke` reuses Experiment 01's representative formal-model solves; it is not a new independent experiment. No duplicate input dataset is stored here.
