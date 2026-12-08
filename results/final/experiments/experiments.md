# Controlled experiments

## Shift experiment (shuffled hospitals, one injected difference)

Per-case paired tests; gap = local head minus local stem.

| Injected | Strength | Cases | Head − stem | p | Norm − FedAvg+ft | p | Head − FedAvg+ft | p | Stem − FedAvg+ft | p |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| none | 0 | 764 | +0.0144 | 2.9e-38 | -0.0029 | 1.2e-09 | -0.0005 | 0.930 | -0.0149 | 1.7e-42 |
| intensity | 0.3 | 764 | +0.0088 | 1.1e-11 | -0.0039 | 8.0e-06 | -0.0029 | 3.8e-05 | -0.0118 | 9.2e-26 |
| intensity | 0.6 | 764 | +0.0010 | 0.548 | -0.0055 | 3.1e-04 | -0.0083 | 7.3e-16 | -0.0093 | 5.2e-12 |
| label | 2 | 764 | -0.0181 | 1.9e-23 | +0.0204 | 2.0e-38 | +0.0016 | 0.964 | +0.0197 | 2.8e-33 |
| label | 4 | 764 | -0.0323 | 5.1e-44 | +0.0062 | 9.1e-15 | -0.0190 | 2.7e-20 | +0.0133 | 6.0e-26 |

Change in head − stem gap relative to no injected shift (paired by case):

| Injected | Strength | Δ gap | p |
| --- | --: | --: | --: |
| intensity | 0.3 | -0.0055 | 6.8e-08 |
| intensity | 0.6 | -0.0134 | 6.1e-16 |
| label | 2 | -0.0325 | 1.3e-40 |
| label | 4 | -0.0466 | 1.1e-55 |

## Size experiment (two large hospitals capped; rest unchanged)

Test cases of site01, site18, folds [0, 1, 2]. Δ = method minus FedAvg+ft at the same cap.

| Training cases | decoder_local | local | norm_local | out_local_1 |
| --- | --: | --: | --: | --: |
| 5 | -0.085* | -0.127* | -0.005* | -0.004* |
| 10 | -0.030* | -0.063* | -0.002 | -0.007* |
| 20 | -0.005* | -0.010* | -0.000* | -0.001 |
| 40 | +0.004* | +0.006* | -0.002* | -0.001 |
| 80 | -0.000* | -0.001* | -0.001 | -0.001* |
| full | -0.001 | -0.002 | +0.001 | -0.001 |

\* p < 0.05 (paired Wilcoxon).

Within-case change of Δ from the uncapped hospital to each cap (same test cases, so this is the effect of the cap itself):

| Method | 5 | 10 | 20 | 40 | 80 |
| --- | --: | --: | --: | --: | --: |
| `decoder_local` | -0.084 (p 7.4e-75) | -0.029 (p 1.2e-49) | -0.004 (p 4.6e-05) | +0.005 (p 3.1e-11) | +0.001 (p 2.0e-05) |
| `local` | -0.125 (p 4.5e-79) | -0.061 (p 5.0e-63) | -0.008 (p 0.012) | +0.008 (p 4.6e-19) | +0.001 (p 1.0e-09) |
| `norm_local` | -0.006 (p 5.1e-04) | -0.003 (p 0.248) | -0.001 (p 0.192) | -0.003 (p 0.005) | -0.002 (p 0.435) |
| `out_local_1` | -0.004 (p 0.030) | -0.006 (p 4.1e-05) | -0.001 (p 0.207) | +0.000 (p 0.983) | +0.000 (p 0.811) |

Trend of Δ with training cases (Spearman over the cap levels, cap as rank; few points, low power):

- `decoder_local`: rho = +0.77 (p = 0.072)
- `local`: rho = +0.77 (p = 0.072)
- `norm_local`: rho = +0.83 (p = 0.042)
- `out_local_1`: rho = +0.71 (p = 0.111)

## Size experiment: controls

No runs yet.

## Parameter-matched pair (128 local parameters each)

Normalization of the first block (`norm_only_stem`) vs of the last decoder stage (`norm_only_dec4`); seed 0, all five folds. Hospitals: where the first is better (hospital means).

| Setting | Cases | Stem norm − dec4 norm | p | Hospitals | Stem norm − FedAvg | p | Dec4 norm − FedAvg | p |
| --- | --: | --: | --: | --: | --: | --: | --: | --: |
| site | 1251 | +0.0011 | 0.023 | 13/23 | +0.0025 | 3.0e-07 | +0.0014 | 1.9e-05 |
| modality | 1251 | +0.0051 | 2.0e-06 | 16/23 | +0.0064 | 1.5e-05 | +0.0013 | 0.321 |
| site_modality | 1251 | +0.0104 | 3.3e-05 | 18/23 | +0.0148 | 1.5e-10 | +0.0043 | 4.1e-06 |

## Missing-sequence assignments (who lacks which sequence, redrawn)

Seed 0, folds 0–2. Assignment 0 is the main grid. Δ gap: within-case change of head − stem from real hospitals with all sequences (`site`) to the same hospitals with sequences missing.

| Setting | Assignment | Cases | Head − stem | p | Δ gap vs all sequences | p | Norm − FedAvg+ft | p | Stem − FedAvg+ft | p |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| site_modality | 0 | 764 | -0.0075 | 0.008 | -0.0210 | 2.5e-09 | -0.0021 | 0.060 | -0.0071 | 0.131 |
| site_modality | 1 | 764 | -0.0025 | 0.187 | -0.0160 | 2.8e-05 | -0.0045 | 9.7e-04 | -0.0102 | 3.4e-06 |
| site_modality | 2 | 764 | -0.0018 | 0.073 | -0.0152 | 1.5e-07 | +0.0005 | 0.349 | -0.0035 | 0.496 |
| modality | 0 | 764 | -0.0028 | 0.840 |  |  | -0.0017 | 0.002 | -0.0075 | 8.9e-07 |
| modality | 1 | 764 | -0.0018 | 0.002 |  |  | +0.0002 | 6.0e-04 | -0.0054 | 1.8e-06 |
| modality | 2 | 764 | +0.0038 | 0.404 |  |  | -0.0008 | 0.058 | -0.0080 | 0.005 |

Mixed models at a hospital with 8 training cases (one row per case, random intercept per hospital, size = log2 training cases centred at 8):

| Assignment | Head − stem, sequences missing | 95% CI | p | Change from all sequences | 95% CI | p |
| --: | --: | --- | --: | --: | --- | --: |
| 0 | -0.038 | [-0.091, +0.014] | 0.149 | -0.095 | [-0.149, -0.041] | 5.2e-04 |
| 1 | -0.011 | [-0.039, +0.017] | 0.444 | -0.067 | [-0.098, -0.037] | 1.8e-05 |
| 2 | +0.017 | [-0.013, +0.048] | 0.259 | -0.040 | [-0.072, -0.008] | 0.014 |

