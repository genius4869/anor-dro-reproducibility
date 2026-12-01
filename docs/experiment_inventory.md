# Experiment inventory for the current manuscript

Verified against the current `main_anor.tex`, its compiled `main_anor.aux`, and the packaged CSV/JSON/NPZ data on 2026-12-01. The table and figure numbers below are from that compiled revision. Paths and commands are relative to the repository root.

## Counts and reuse

- An **information instance** is one draw of the source samples; it is not one model output.
- An **instance-configuration case** additionally fixes capacity, cost ratio, sample-size prefix, or mixture weight when that configuration is applied repeatedly to the same samples.
- **Archived model rows** count input decision records used by that module, including reused records. Aggregate curve/table rows are not decision records.
- Module totals must not be added to obtain an independent sample count. Modules 01, 06, 07 and 08 share `data/main`; module 02 copies the main instances for a self-contained Wasserstein comparison. Module 11 uses nested prefixes, and modules 05 and 10 reuse each instance across capacities and cost ratios respectively.

## Current manuscript mapping

| Module | Manuscript location | Tables / figures | Independent test instances used | Configuration cases | Archived model rows |
|---|---|---|---:|---:|---:|
| 01_main | Section 4.2.1 (p. 20) | Table 3 (p. 20); Table 4 (p. 20); Table 5 (p. 21); Figure 1 (p. 21) | 1,800 | 1,800 | 10,800 |
| 02_wasserstein | Section 4.2.2 (p. 21) | Table 6 (p. 22) | 1,800 | 1,800 | 7,200 |
| 03_repair_comparison | Section 4.3.1 (p. 22) | Table 7 (p. 22) | 800 | 800 | 2,400 |
| 04_statistical_calibration | Section 4.3.2 (p. 23) | Table 8 (p. 23) | 800 | 800 | 4,000 |
| 05_multi_product | Section 4.4 (p. 23) | Table 9 (p. 24) | 800 | 2,400 | 12,000 |
| 06_original_sensitivity | Section 4.5.1 (p. 25) | Figure 2 (p. 25); Figure 3 (p. 26); Table 10 (p. 28) | 12,400 | 12,400 | 63,800 |
| 07_saa_weight | Section 4.5.2 (p. 25) | Figure 4 (p. 26) | 1,800 | 181,800 | 10,800 |
| 08_information_quality | Section 4.5.3 (p. 26) | Figure 5 (p. 27); Table 10 (p. 28) | 10,000 | 10,000 | 35,600 |
| 09_source_reliability | Section 4.5.4 (p. 27) | Figure 6 (p. 28) | 3,600 | 3,600 | 18,000 |
| 10_distribution_shape | Section 4.5.5 (p. 29) | Figure 7 (p. 29) | 1,800 | 3,600 | 18,000 |
| 11_retailer_samples | Section 4.5.6 (p. 30) | Figure 8 (p. 30) | 800 | 3,200 | 16,000 |

Table 3 belongs to Section 4.1.1 (p. 19; table on p. 20). Table 10 belongs to Section 4.5.3, although its float is placed on p. 28. The Table 10 references under both modules 06 and 08 reflect its two data sources, not two different tables.

## Module selection and data paths

### 01_main: Main performance comparison

Select experiment=cost_ratio and alpha in {0.4,0.5,0.6}; do not use the obsolete experiment=main data. Six archived methods include W-Single (DRO_W): Table 4 uses five methods (9000 rows); Figure 1 uses four (7200 rows). Table 3 is in Section 4.1.1. These 1800 instances are reused in 02, 06 and 07.

Source: Final exact-LP evaluation with lower-truncated normal target costs and calibrated SAA-D; shared source provenance is in docs/main_source_provenance.json.

Data: `data/main/samples`; `data/main/conditions.json`; `data/main/frozen_dro_parameters.json`; `data/main/frozen_saa_weights.json`.

Archived results: `data/main/final_results.csv.gz`.

```shell
python experiments/01_main/run.py report
```

### 02_wasserstein: Single-source and dual-source Wasserstein comparison

5400 rows for AD/W-Single/W-Dual plus 1800 AM rows, all on the same 1800 information instances as 01. W-Single radius=0; W-Dual=(0.79327564,0.68508171). Copies of shared instances do not create additional independent observations.

Source: Final exact-LP Wasserstein synchronization; AM matched from the current main cost_ratio results at alpha=0.4,0.5,0.6.

Data: `experiments/02_wasserstein/data`; `experiments/02_wasserstein/configs`.

Archived results: `experiments/02_wasserstein/results/test_results.csv`; `experiments/02_wasserstein/results/am_results.csv`.

```shell
python experiments/02_wasserstein/run.py report
```

### 03_repair_comparison: Equal radius enlargement and endogenous repair

Three methods on all 800 instances are retained. Table 7 uses the fixed common AD-conflict subset of 734 instances (2202 model rows). Online_Equal adds 0.55 times the conflict gap to each radius; no endogenous slack in the online model.

Source: Reply 1.1 original-data comparison with final lower-truncated target costs and calibrated SAA-D weight 0.82.

Data: `experiments/03_repair_comparison/data`; `experiments/03_repair_comparison/config`.

Archived results: `experiments/03_repair_comparison/results/trial_results.csv`.

```shell
python experiments/03_repair_comparison/run.py report
```

### 04_statistical_calibration: Statistical calibration versus tuned radii

Five configurations on 800 common bounded-support instances. Table 8 has separate fixed conflict cohorts: AD 717 and AM 46; each panel compares its statistical/tuned configurations with the same SAA-D. The two panels may overlap and are not independent sample totals.

Source: Reply 1.1 common bounded-support comparison; final calibrated SAA-D weight 0.89 and source-specific bias bounds.

Data: `experiments/04_statistical_calibration/data`; `experiments/04_statistical_calibration/config`.

Archived results: `experiments/04_statistical_calibration/results/trial_results.csv`.

```shell
python experiments/04_statistical_calibration/run.py report
```

### 05_multi_product: Two products with shared storage

800 joint two-product information instances reused at capacities 100,160,500; five methods give 12000 decisions. Methods are MP-AD, MP-AM, MP-SAA-D, MP-DRO-S and Online-Shared. Online-Tuned is excluded. Paired aggregation keeps the three capacities of each instance together.

Source: Final multi-product results with calibrated SAA-D product weights (0.76,0.87), from the 2026-11-17 update.

Data: `experiments/05_multi_product/data`; `experiments/05_multi_product/configs`.

Archived results: `experiments/05_multi_product/results/results.csv`.

```shell
python experiments/05_multi_product/run.py report
```

### 06_original_sensitivity: Platform samples, costs, variability and shifts

12400 instances = 4200 cost-ratio + 3600 CV + 3000 platform-size + 1600 shift instances. Five standard methods yield 62000 rows; 1800 W-Single rows in the main cost-ratio subset give 63800 archived input rows. Figures 2-3 use four methods (49600 rows). The 1800 main instances are a subset, not additional samples. Selected platform-size and shift ordering results also feed Table 10 in Section 4.5.3.

Source: Current exact-LP shared results, including final SAA-D calibration and lower-truncated target costs.

Data: `data/main/samples`; `data/main/conditions.json`; `data/main/frozen_dro_parameters.json`; `data/main/frozen_saa_weights.json`.

Archived results: `data/main/final_results.csv.gz`.

```shell
python experiments/06_original_sensitivity/run.py report
```

### 07_saa_weight: SAA-D empirical mixture-weight sensitivity

No new random samples. 1800 existing instances x 101 weights (0 to 1 by 0.01) give 181800 SAA-D decision evaluations, aggregated to 303 alpha-by-weight curve rows. The 10800 archived shared baseline rows include 1800 AD observations used for the horizontal reference; they are not archived weight-grid decisions.

Source: Recomputed empirical-mixture-weight sweep on exactly the current 01 main information samples; archived Figure 4 curve.

Data: `data/main/samples`; `data/main/conditions.json`; `data/main/frozen_saa_weights.json`.

Archived results: `data/main/final_results.csv.gz`; `experiments/07_saa_weight/reference/curve.csv`.

```shell
python experiments/07_saa_weight/run.py report
```

### 08_information_quality: Information quality and ordering decisions

6400 information-quality instances x five methods = 32000 rows; budget analysis has 3600 distinct instances, 1800 for AD and 1800 independently sampled for AM, giving 3600 rows. Figure 5 uses four of the quality methods (25600 rows). Table 10 also reuses platform-size and shift results from 06; these reused rows are not added to the 10000-instance/35600-row count.

Source: Current exact-LP information-quality and model-specific budget sensitivity results with updated SAA-D.

Data: `data/main/samples`; `data/main/conditions.json`; `data/main/budget_conditions.json`; `data/main/frozen_dro_parameters.json`; `data/main/frozen_saa_weights.json`.

Archived results: `data/main/final_results.csv.gz`.

```shell
python experiments/08_information_quality/run.py report
```

### 09_source_reliability: Relative source reliability

Three environments, 1200 test instances each, five methods. Independent calibration uses 1800 further instances. No online comparison is included.

Source: Three reliability environments calibrated separately; final calibrated SAA-D weights for each environment.

Data: `experiments/09_source_reliability/data`; `experiments/09_source_reliability/calibration`.

Archived results: `experiments/09_source_reliability/results/results.csv`.

```shell
python experiments/09_source_reliability/run.py report
```

### 10_distribution_shape: Skewness and upper-tail differences

The same 1800 information instances are evaluated at alpha=0.6 and 0.9, producing 3600 instance-cost cases and 18000 five-method rows. The 1800 include 800 skewness, 800 tail-shape and 200 unbiased reference instances. Figure 7 displays the skewness/tail groups; full records retain the reference group. Independent calibration has 800 information instances.

Source: Final jointly calibrated AD distribution-shape experiment with updated SAA-D weights.

Data: `experiments/10_distribution_shape/data`; `experiments/10_distribution_shape/calibration`.

Archived results: `experiments/10_distribution_shape/results/results.csv`.

```shell
python experiments/10_distribution_shape/run.py report
```

### 11_retailer_samples: Retailer sample size

800 independent base instances use nested retailer prefixes at N_R=10,20,50,100: 3200 stored information rows and 16000 five-method results. Repeated prefixes are not 3200 independent draws. Independent calibration has 400 base instances, stored as 1600 sample-size cases.

Source: Final retailer-sample-size sensitivity with separately frozen SAA-D weight for each sample size.

Data: `experiments/11_retailer_samples/data`; `experiments/11_retailer_samples/calibration`.

Archived results: `experiments/11_retailer_samples/results/results.csv`.

```shell
python experiments/11_retailer_samples/run.py report
```

## Verification scope

This inventory checks file existence, data row counts, unique instance/base-instance identifiers, the current runner selection predicates, and LaTeX cross-reference numbers. It does not claim that summing module counts produces independent replications. The detailed solver and numerical reproduction checks are recorded in each experiment directory.

Manuscript identification (SHA-256):

- `main_anor.tex`: `842ad991cfd598af3b9bb74aaabd2bfaa15fadb4738acbb4b2554f41438adb96`
- `main_anor.aux`: `a128467ba8c1a60476d9ef69a40c53e7277ef3dbef7a86824ad2f98db62f9d2c`
