# PLayer-FL, the prefix-only search space and the unrestricted one

Per-case paired Wilcoxon tests; Dice is the mean over regions. See the script's docstring for the procedures. A prefix split federates the first blocks and keeps the rest local (`out_local_k`: the last k blocks local).

## brats / site

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_2`, `out_local_3`, `out_local_4`, `out_local_5`, `out_local_6`, `out_local_7`, `out_local_8`, `out_local_9`, `local` (11 of 11). Unrestricted: 16 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| PLayer-FL (its own rule) | 1251 | 0.8818 | -0.0092 | 2.2e-07 |  |  | `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2` |
| Best prefix split, chosen on validation | 1251 | 0.8909 |  |  | +0.0092 | 2.2e-07 | `out_local_1`, `out_local_1`, `out_local_1`, `out_local_1`, `out_local_1` |
| Best prefix split per hospital, on validation | 1251 | 0.8898 | -0.0012 | 0.861 | +0.0080 | 4.8e-06 |  |
| Best unrestricted split, chosen on validation | 1251 | 0.8909 |  |  | +0.0092 | 2.2e-07 | `out_local_1`, `out_local_1`, `out_local_1`, `out_local_1`, `out_local_1` |
| Best unrestricted split per hospital, on validation | 1251 | 0.8896 | -0.0013 | 0.038 | +0.0079 | 7.0e-12 |  |
| Prefix ceiling (best on test) | 1251 | 0.8909 |  |  | +0.0092 | 2.2e-07 | `out_local_1` |
| Unrestricted ceiling (best on test) | 1251 | 0.8909 |  |  | +0.0092 | 2.2e-07 | `out_local_1` |
| FedAvg + fine-tuning (reference) | 1251 | 0.8887 | -0.0022 | 0.975 | +0.0069 | 7.0e-07 |  |

PLayer-FL's last federated block by threshold t, per fold: t=1.5: dec3, dec3, dec3, dec3, dec3; t=2.0: dec3, dec3, dec3, dec3, dec3; t=3.0: dec3, dec3, dec4, dec3, dec4; t=5.0: dec4, dec4, dec4, dec4, dec4

## brats / modality

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_2`, `out_local_3`, `out_local_4`, `out_local_5`, `out_local_6`, `out_local_7`, `out_local_8`, `out_local_9`, `local` (11 of 11). Unrestricted: 16 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| PLayer-FL (its own rule) | 1251 | 0.7921 | -0.0018 | 0.422 |  |  | `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2` |
| Best prefix split, chosen on validation | 1251 | 0.7939 |  |  | +0.0018 | 0.422 | `out_local_1`, `fedavg`, `out_local_1`, `fedavg`, `out_local_1` |
| Best prefix split per hospital, on validation | 1251 | 0.7989 | +0.0050 | 3.3e-12 | +0.0068 | 1.2e-15 |  |
| Best unrestricted split, chosen on validation | 1251 | 0.8007 | +0.0068 | 3.8e-04 | +0.0086 | 1.4e-06 | `norm_local`, `norm_local`, `norm_local`, `norm_local`, `norm_local` |
| Best unrestricted split per hospital, on validation | 1251 | 0.8042 | +0.0103 | 2.3e-15 | +0.0121 | 5.3e-19 |  |
| Prefix ceiling (best on test) | 1251 | 0.7935 | -0.0004 | 0.020 | +0.0014 | 0.194 | `fedavg` |
| Unrestricted ceiling (best on test) | 1251 | 0.8007 | +0.0068 | 3.8e-04 | +0.0086 | 1.4e-06 | `norm_local` |
| FedAvg + fine-tuning (reference) | 1251 | 0.8022 | +0.0083 | 6.0e-13 | +0.0101 | 1.0e-11 |  |

PLayer-FL's last federated block by threshold t, per fold: t=1.5: dec3, dec3, dec3, dec3, dec3; t=2.0: dec3, dec3, dec3, dec3, dec3; t=3.0: dec3, dec3, dec3, dec3, dec3; t=5.0: dec3, dec4, dec3, dec4, dec3

## brats / site_modality

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_2`, `out_local_3`, `out_local_4`, `out_local_5`, `out_local_6`, `out_local_7`, `out_local_8`, `out_local_9`, `local` (11 of 11). Unrestricted: 16 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| PLayer-FL (its own rule) | 1251 | 0.7894 | +0.0041 | 0.015 |  |  | `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2` |
| Best prefix split, chosen on validation | 1251 | 0.7853 |  |  | -0.0041 | 0.015 | `out_local_2`, `out_local_2`, `out_local_2`, `out_local_1`, `out_local_1` |
| Best prefix split per hospital, on validation | 1251 | 0.7920 | +0.0068 | 5.5e-10 | +0.0026 | 0.011 |  |
| Best unrestricted split, chosen on validation | 1251 | 0.7968 | +0.0115 | 2.1e-04 | +0.0074 | 0.044 | `in_local_1`, `norm_local`, `norm_local`, `norm_local`, `norm_only_stem` |
| Best unrestricted split per hospital, on validation | 1251 | 0.8000 | +0.0147 | 7.3e-21 | +0.0106 | 8.1e-16 |  |
| Prefix ceiling (best on test) | 1251 | 0.7863 | +0.0010 | 0.097 | -0.0031 | 0.027 | `out_local_2` |
| Unrestricted ceiling (best on test) | 1251 | 0.7968 | +0.0115 | 1.2e-05 | +0.0074 | 0.010 | `norm_local` |
| FedAvg + fine-tuning (reference) | 1251 | 0.7973 | +0.0120 | 4.5e-06 | +0.0079 | 0.005 |  |

PLayer-FL's last federated block by threshold t, per fold: t=1.5: dec3, dec3, dec3, dec3, dec3; t=2.0: dec3, dec3, dec3, dec3, dec3; t=3.0: dec3, dec3, dec3, dec3, dec3; t=5.0: dec4, dec4, dec4, dec4, dec4

## isles / site

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 7 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| PLayer-FL (its own rule) | 249 | 0.6556 | -0.0024 | 0.724 |  |  | `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2` |
| Best prefix split, chosen on validation | 249 | 0.6580 |  |  | +0.0024 | 0.724 | `fedavg`, `fedavg`, `out_local_1`, `fedavg`, `fedavg` |
| Best prefix split per hospital, on validation | 249 | 0.6600 | +0.0020 | 0.664 | +0.0044 | 0.526 |  |
| Best unrestricted split, chosen on validation | 249 | 0.6580 |  |  | +0.0024 | 0.724 | `fedavg`, `fedavg`, `out_local_1`, `fedavg`, `fedavg` |
| Best unrestricted split per hospital, on validation | 249 | 0.6503 | -0.0077 | 0.924 | -0.0053 | 0.963 |  |
| Prefix ceiling (best on test) | 249 | 0.6597 | +0.0017 | 0.710 | +0.0041 | 0.644 | `out_local_1` |
| Unrestricted ceiling (best on test) | 249 | 0.6599 | +0.0019 | 0.138 | +0.0043 | 0.250 | `norm_local` |
| FedAvg + fine-tuning (reference) | 249 | 0.6500 | -0.0080 | 0.649 | -0.0056 | 0.519 |  |

PLayer-FL's last federated block by threshold t, per fold: t=1.5: dec3, dec3, dec3, dec3, dec3; t=2.0: dec3, dec3, dec3, dec3, dec3; t=3.0: dec3, dec3, dec3, dec3, dec3; t=5.0: dec3, dec3, dec3, dec3, dec3

## isles / modality

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 7 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| PLayer-FL (its own rule) | 249 | 0.6475 | -0.0030 | 0.898 |  |  | `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2` |
| Best prefix split, chosen on validation | 249 | 0.6506 |  |  | +0.0030 | 0.898 | `fedavg`, `fedavg`, `fedavg`, `out_local_1`, `fedavg` |
| Best prefix split per hospital, on validation | 249 | 0.6478 | -0.0028 | 0.484 | +0.0003 | 0.481 |  |
| Best unrestricted split, chosen on validation | 249 | 0.6499 | -0.0007 | 0.172 | +0.0024 | 0.834 | `fedavg`, `fedavg`, `norm_local`, `out_local_1`, `norm_local` |
| Best unrestricted split per hospital, on validation | 249 | 0.6579 | +0.0073 | 0.591 | +0.0104 | 0.900 |  |
| Prefix ceiling (best on test) | 249 | 0.6512 | +0.0006 | 0.882 | +0.0037 | 0.695 | `fedavg` |
| Unrestricted ceiling (best on test) | 249 | 0.6517 | +0.0011 | 0.739 | +0.0041 | 0.949 | `norm_local` |
| FedAvg + fine-tuning (reference) | 249 | 0.6589 | +0.0083 | 0.010 | +0.0113 | 0.377 |  |

PLayer-FL's last federated block by threshold t, per fold: t=1.5: dec3, dec3, dec3, dec3, dec3; t=2.0: dec3, dec3, dec3, dec3, dec3; t=3.0: dec3, dec3, dec3, dec3, dec3; t=5.0: dec3, dec3, dec3, dec3, dec3

## isles / site_modality

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 7 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| PLayer-FL (its own rule) | 249 | 0.6429 | -0.0109 | 0.331 |  |  | `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2` |
| Best prefix split, chosen on validation | 249 | 0.6538 |  |  | +0.0109 | 0.331 | `fedavg`, `fedavg`, `fedavg`, `out_local_1`, `out_local_1` |
| Best prefix split per hospital, on validation | 249 | 0.6503 | -0.0034 | 0.337 | +0.0074 | 0.306 |  |
| Best unrestricted split, chosen on validation | 249 | 0.6550 | +0.0012 | 0.299 | +0.0121 | 0.104 | `in_local_5`, `norm_local`, `fedavg`, `out_local_1`, `norm_local` |
| Best unrestricted split per hospital, on validation | 249 | 0.6459 | -0.0079 | 0.465 | +0.0030 | 0.397 |  |
| Prefix ceiling (best on test) | 249 | 0.6522 | -0.0016 | 0.336 | +0.0093 | 0.354 | `out_local_1` |
| Unrestricted ceiling (best on test) | 249 | 0.6522 | -0.0016 | 0.336 | +0.0093 | 0.354 | `out_local_1` |
| FedAvg + fine-tuning (reference) | 249 | 0.6516 | -0.0022 | 0.890 | +0.0087 | 0.203 |  |

PLayer-FL's last federated block by threshold t, per fold: t=1.5: dec3, dec3, dec3, dec3, dec3; t=2.0: dec3, dec3, dec3, dec3, dec3; t=3.0: dec3, dec3, dec3, dec3, dec3; t=5.0: dec3, dec3, dec3, dec3, dec3

## kits / site

Prefix splits available on all 5 folds: `fedavg`, `out_local_1`, `out_local_5`, `local` (4 of 11). Unrestricted: 7 splits.

| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |
| --- | --: | --: | --: | --: | --: | --: | --- |
| PLayer-FL (its own rule) | 96 | 0.7125 | -0.0238 | 0.013 |  |  | `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2`, `out_local_2` |
| Best prefix split, chosen on validation | 96 | 0.7362 |  |  | +0.0238 | 0.013 | `fedavg`, `out_local_1`, `fedavg`, `fedavg`, `fedavg` |
| Best prefix split per hospital, on validation | 96 | 0.7230 | -0.0133 | 0.137 | +0.0105 | 0.078 |  |
| Best unrestricted split, chosen on validation | 96 | 0.7362 |  |  | +0.0238 | 0.013 | `fedavg`, `out_local_1`, `fedavg`, `fedavg`, `fedavg` |
| Best unrestricted split per hospital, on validation | 96 | 0.7223 | -0.0139 | 0.035 | +0.0098 | 0.148 |  |
| Prefix ceiling (best on test) | 96 | 0.7344 | -0.0019 | 0.794 | +0.0219 | 0.017 | `fedavg` |
| Unrestricted ceiling (best on test) | 96 | 0.7344 | -0.0019 | 0.794 | +0.0219 | 0.017 | `fedavg` |
| FedAvg + fine-tuning (reference) | 96 | 0.7293 | -0.0069 | 0.518 | +0.0168 | 0.067 |  |

PLayer-FL's last federated block by threshold t, per fold: t=1.5: dec3, dec3, dec3, dec3, dec3; t=2.0: dec3, dec3, dec3, dec3, dec3; t=3.0: dec3, dec3, dec3, dec3, dec3; t=5.0: dec3, dec3, dec3, dec3, dec3

