# PLayer-FL, the prefix-only search space and the unrestricted one

Per-case paired Wilcoxon tests; Dice is the mean over regions. See the script's docstring for the procedures. A prefix split federates the first blocks and keeps the rest local (`out_local_k`: the last k blocks local).

## brats / site

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 9 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| Best prefix split, chosen on validation | 1251 | 0.8909 |  |  |  |  | `out_local_1`, `out_local_1`, `out_local_1`, `out_local_1`, `out_local_1` |
| Best prefix split per hospital, on validation | 1251 | 0.8898 | -0.0011 | 0.005 |  |  |  |
| Best unrestricted split, chosen on validation | 1251 | 0.8909 |  |  |  |  | `out_local_1`, `out_local_1`, `out_local_1`, `out_local_1`, `out_local_1` |
| Best unrestricted split per hospital, on validation | 1251 | 0.8897 | -0.0012 | 0.402 |  |  |  |
| Prefix ceiling (best on test) | 1251 | 0.8909 |  |  |  |  | `out_local_1` |
| Unrestricted ceiling (best on test) | 1251 | 0.8909 |  |  |  |  | `out_local_1` |
| FedAvg + fine-tuning (reference) | 1251 | 0.8887 | -0.0022 | 0.975 |  |  |  |

## brats / modality

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 9 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| Best prefix split, chosen on validation | 1251 | 0.7939 |  |  |  |  | `out_local_1`, `fedavg`, `out_local_1`, `fedavg`, `out_local_1` |
| Best prefix split per hospital, on validation | 1251 | 0.7972 | +0.0033 | 9.4e-11 |  |  |  |
| Best unrestricted split, chosen on validation | 1251 | 0.8007 | +0.0068 | 3.8e-04 |  |  | `norm_local`, `norm_local`, `norm_local`, `norm_local`, `norm_local` |
| Best unrestricted split per hospital, on validation | 1251 | 0.8035 | +0.0096 | 7.2e-14 |  |  |  |
| Prefix ceiling (best on test) | 1251 | 0.7935 | -0.0004 | 0.020 |  |  | `fedavg` |
| Unrestricted ceiling (best on test) | 1251 | 0.8007 | +0.0068 | 3.8e-04 |  |  | `norm_local` |
| FedAvg + fine-tuning (reference) | 1251 | 0.8022 | +0.0083 | 6.0e-13 |  |  |  |

## brats / site_modality

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 9 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| Best prefix split, chosen on validation | 1251 | 0.7849 |  |  |  |  | `out_local_1`, `fedavg`, `out_local_1`, `out_local_1`, `out_local_1` |
| Best prefix split per hospital, on validation | 1251 | 0.7898 | +0.0049 | 1.1e-09 |  |  |  |
| Best unrestricted split, chosen on validation | 1251 | 0.7968 | +0.0119 | 2.2e-05 |  |  | `in_local_1`, `norm_local`, `norm_local`, `norm_local`, `norm_only_stem` |
| Best unrestricted split per hospital, on validation | 1251 | 0.7991 | +0.0142 | 5.0e-21 |  |  |  |
| Prefix ceiling (best on test) | 1251 | 0.7842 | -0.0007 | 0.911 |  |  | `out_local_1` |
| Unrestricted ceiling (best on test) | 1251 | 0.7968 | +0.0119 | 3.1e-08 |  |  | `norm_local` |
| FedAvg + fine-tuning (reference) | 1251 | 0.7973 | +0.0124 | 2.7e-08 |  |  |  |

## isles / site

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 7 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| Best prefix split, chosen on validation | 249 | 0.6580 |  |  |  |  | `fedavg`, `fedavg`, `out_local_1`, `fedavg`, `fedavg` |
| Best prefix split per hospital, on validation | 249 | 0.6600 | +0.0020 | 0.664 |  |  |  |
| Best unrestricted split, chosen on validation | 249 | 0.6580 |  |  |  |  | `fedavg`, `fedavg`, `out_local_1`, `fedavg`, `fedavg` |
| Best unrestricted split per hospital, on validation | 249 | 0.6503 | -0.0077 | 0.924 |  |  |  |
| Prefix ceiling (best on test) | 249 | 0.6597 | +0.0017 | 0.710 |  |  | `out_local_1` |
| Unrestricted ceiling (best on test) | 249 | 0.6599 | +0.0019 | 0.138 |  |  | `norm_local` |
| FedAvg + fine-tuning (reference) | 249 | 0.6500 | -0.0080 | 0.649 |  |  |  |

## isles / modality

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 7 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| Best prefix split, chosen on validation | 249 | 0.6506 |  |  |  |  | `fedavg`, `fedavg`, `fedavg`, `out_local_1`, `fedavg` |
| Best prefix split per hospital, on validation | 249 | 0.6478 | -0.0028 | 0.484 |  |  |  |
| Best unrestricted split, chosen on validation | 249 | 0.6499 | -0.0007 | 0.172 |  |  | `fedavg`, `fedavg`, `norm_local`, `out_local_1`, `norm_local` |
| Best unrestricted split per hospital, on validation | 249 | 0.6579 | +0.0073 | 0.591 |  |  |  |
| Prefix ceiling (best on test) | 249 | 0.6512 | +0.0006 | 0.882 |  |  | `fedavg` |
| Unrestricted ceiling (best on test) | 249 | 0.6517 | +0.0011 | 0.739 |  |  | `norm_local` |
| FedAvg + fine-tuning (reference) | 249 | 0.6589 | +0.0083 | 0.010 |  |  |  |

## isles / site_modality

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 7 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| Best prefix split, chosen on validation | 249 | 0.6538 |  |  |  |  | `fedavg`, `fedavg`, `fedavg`, `out_local_1`, `out_local_1` |
| Best prefix split per hospital, on validation | 249 | 0.6503 | -0.0034 | 0.337 |  |  |  |
| Best unrestricted split, chosen on validation | 249 | 0.6550 | +0.0012 | 0.299 |  |  | `in_local_5`, `norm_local`, `fedavg`, `out_local_1`, `norm_local` |
| Best unrestricted split per hospital, on validation | 249 | 0.6459 | -0.0079 | 0.465 |  |  |  |
| Prefix ceiling (best on test) | 249 | 0.6522 | -0.0016 | 0.336 |  |  | `out_local_1` |
| Unrestricted ceiling (best on test) | 249 | 0.6522 | -0.0016 | 0.336 |  |  | `out_local_1` |
| FedAvg + fine-tuning (reference) | 249 | 0.6516 | -0.0022 | 0.890 |  |  |  |

## kits / site

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 7 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| Best prefix split, chosen on validation | 96 | 0.7362 |  |  |  |  | `fedavg`, `out_local_1`, `fedavg`, `fedavg`, `fedavg` |
| Best prefix split per hospital, on validation | 96 | 0.7230 | -0.0133 | 0.137 |  |  |  |
| Best unrestricted split, chosen on validation | 96 | 0.7362 |  |  |  |  | `fedavg`, `out_local_1`, `fedavg`, `fedavg`, `fedavg` |
| Best unrestricted split per hospital, on validation | 96 | 0.7223 | -0.0139 | 0.035 |  |  |  |
| Prefix ceiling (best on test) | 96 | 0.7344 | -0.0019 | 0.794 |  |  | `fedavg` |
| Unrestricted ceiling (best on test) | 96 | 0.7344 | -0.0019 | 0.794 |  |  | `fedavg` |
| FedAvg + fine-tuning (reference) | 96 | 0.7293 | -0.0069 | 0.518 |  |  |  |

