# Key tests (hospital level, 5 folds)

Each hospital's Dice is the mean over all its test cases across the five folds; tests are paired two-sided Wilcoxon over the 23 hospitals.

## 1. Local head minus local stem, by setting

| Setting | Gap (Dice) | Hospitals favouring head | p (gap = 0) |
| --- | --: | --: | --: |
| site | +0.0424 | 22/23 | 4.8e-07 |
| modality | +0.0035 | 16/23 | 0.39 |
| site_modality | -0.0492 | 9/23 | 0.17 |

Change in gap from real hospitals to the same hospitals with missing sequences: -0.0917 (p = 0.0017).

With fine-tuning: +0.0461 (23/23) vs -0.0060 (14/23), change p = 0.025.

## 2. Split + fine-tuning vs fine-tuning alone

| Setting | Method | Δ Dice | Better / worse | p | Holm p (9 tests) |
| --- | --- | --: | --: | --: | --: |
| site | `norm_local+ft` | -0.0025 | 8 / 15 | 0.25 | 0.57 |
| site | `in_local_1+ft` | -0.0406 | 0 / 23 | 2.4e-07 | 2.1e-06 |
| site | `out_local_1+ft` | +0.0055 | 16 / 7 | 0.11 | 0.56 |
| modality | `norm_local+ft` | -0.0105 | 8 / 15 | 0.11 | 0.56 |
| modality | `in_local_1+ft` | -0.0397 | 5 / 18 | 0.0039 | 0.031 |
| modality | `out_local_1+ft` | -0.0094 | 8 / 15 | 0.19 | 0.57 |
| site_modality | `norm_local+ft` | -0.0061 | 10 / 13 | 0.58 | 0.58 |
| site_modality | `in_local_1+ft` | -0.0166 | 7 / 16 | 0.016 | 0.11 |
| site_modality | `out_local_1+ft` | -0.0226 | 7 / 16 | 0.045 | 0.27 |

`out_local_1+ft` minus `fedavg+ft`, real hospitals, by training cases per hospital:

| Hospital size | Hospitals | Mean Δ | Improved |
| --- | --: | --: | --: |
| <=10 | 14 | +0.0088 | 10 |
| 11-30 | 7 | +0.0004 | 5 |
| >30 | 2 | +0.0000 | 1 |

## 3. Cases from hospitals holding one MRI sequence

| Setting | Method | vs fedavg | p | vs fedavg+ft | p | Cases |
| --- | --- | --: | --: | --: | --: | --: |
| modality | `norm_local` | +0.089 | 6.4e-06 | -0.021 | 0.11 | 49 |
| modality | `in_local_1` | +0.077 | 0.012 | -0.033 | 0.033 | 49 |
| modality | `norm_local+ft` | +0.103 | 4e-07 | -0.007 | 0.52 | 49 |
| modality | `in_local_1+ft` | +0.094 | 0.00071 | -0.016 | 0.17 | 49 |
| site_modality | `norm_local` | +0.102 | 9.6e-05 | -0.025 | 0.058 | 49 |
| site_modality | `in_local_1` | +0.138 | 7.8e-07 | +0.010 | 0.88 | 49 |
| site_modality | `norm_local+ft` | +0.119 | 7.3e-06 | -0.009 | 0.81 | 49 |
| site_modality | `in_local_1+ft` | +0.147 | 8.3e-07 | +0.020 | 0.64 | 49 |

## 4. Δ Dice vs fedavg+ft by hospital size (≤10 / 11–30 / >30 training cases)

| Setting | norm | head | stem | encoder | decoder | local |
| --- | --: | --: | --: | --: | --: | --: |
| site | -0.009 / -0.003 / -0.000 | +0.006 / -0.000 / -0.001 | -0.055 / -0.017 / -0.002 | -0.094 / -0.031 / -0.002 | -0.122 / -0.021 / -0.002 | -0.209 / -0.066 / -0.003 |
| modality | -0.028 / -0.005 / +0.002 | -0.073 / -0.008 / -0.000 | -0.069 / -0.027 / -0.000 | -0.136 / -0.067 / +0.002 | -0.209 / -0.040 / +0.001 | -0.292 / -0.111 / +0.004 |
| site_modality | -0.030 / -0.003 / +0.000 | -0.109 / -0.024 / +0.000 | -0.033 / -0.015 / +0.002 | -0.060 / -0.042 / +0.007 | -0.173 / -0.030 / -0.001 | -0.198 / -0.074 / +0.006 |
