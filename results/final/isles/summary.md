# Results

8217 test predictions from 165 runs. Dice is the mean over Lesion unless named; HD95 is in mm. Seeds are averaged per case before any test. p: paired two-sided Wilcoxon on per-case Dice against the reference, Holm-corrected within each setting.

## isles / modality

Reference: `fedavg+ft`. All methods below cover the same 249 test cases.

| Method | Seeds | Dice | Lesion | HD95 (mm) | Site mean | Worst site | Δ vs ref | Sites better / worse | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `fedavg+ft` | 1 | 0.6589 | 0.6589 | 23.14 | 0.6363 | 0.5729 |  |  |  |
| `out_local_1+ft` | 1 | 0.6562 | 0.6562 | 26.54 | 0.6358 | 0.5443 | -0.0027 | 2 / 2 of 4 | 1.000 |
| `norm_local+ft` | 1 | 0.6547 | 0.6547 | 25.44 | 0.6314 | 0.5477 | -0.0041 | 1 / 3 of 4 | 1.000 |
| `norm_local` | 1 | 0.6517 | 0.6517 | 26.52 | 0.6362 | 0.5631 | -0.0072 | 1 / 3 of 4 | 0.692 |
| `in_local_1` | 1 | 0.6517 | 0.6517 | 21.14 | 0.6180 | 0.5195 | -0.0072 | 1 / 3 of 4 | 0.486 |
| `fedavg` | 1 | 0.6512 | 0.6512 | 24.08 | 0.6232 | 0.5306 | -0.0076 | 1 / 3 of 4 | 0.129 |
| `out_local_1` | 1 | 0.6494 | 0.6494 | 26.28 | 0.6245 | 0.5200 | -0.0094 | 1 / 3 of 4 | 1.000 |
| `in_local_1+ft` | 1 | 0.6443 | 0.6443 | 27.36 | 0.6179 | 0.5247 | -0.0146 | 0 / 4 of 4 | 0.620 |
| `decoder_local` | 1 | 0.6376 | 0.6376 | 28.60 | 0.5863 | 0.4631 | -0.0213 | 0 / 4 of 4 | 1.2e-04 |
| `encoder_local` | 1 | 0.6287 | 0.6287 | 23.30 | 0.5806 | 0.4227 | -0.0301 | 0 / 4 of 4 | 6.1e-06 |
| `local` | 1 | 0.6129 | 0.6129 | 26.62 | 0.5264 | 0.3954 | -0.0460 | 0 / 4 of 4 | 5.0e-08 |

## isles / site

Reference: `fedavg+ft`. All methods below cover the same 249 test cases.

| Method | Seeds | Dice | Lesion | HD95 (mm) | Site mean | Worst site | Δ vs ref | Sites better / worse | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `norm_local` | 1 | 0.6599 | 0.6599 | 23.04 | 0.6149 | 0.4785 | +0.0099 | 2 / 2 of 4 | 1.000 |
| `out_local_1` | 1 | 0.6597 | 0.6597 | 21.90 | 0.6197 | 0.4898 | +0.0097 | 3 / 1 of 4 | 1.000 |
| `fedavg` | 1 | 0.6572 | 0.6572 | 22.73 | 0.6297 | 0.5401 | +0.0072 | 3 / 1 of 4 | 1.000 |
| `norm_local+ft` | 1 | 0.6563 | 0.6563 | 23.25 | 0.6236 | 0.5216 | +0.0063 | 1 / 3 of 4 | 1.000 |
| `out_local_1+ft` | 1 | 0.6544 | 0.6544 | 24.97 | 0.6209 | 0.5056 | +0.0044 | 3 / 1 of 4 | 1.000 |
| `in_local_1+ft` | 1 | 0.6540 | 0.6540 | 27.16 | 0.5367 | 0.2206 | +0.0040 | 2 / 2 of 4 | 1.000 |
| `fedavg+ft` | 1 | 0.6500 | 0.6500 | 23.56 | 0.6268 | 0.5457 |  |  |  |
| `in_local_1` | 1 | 0.6406 | 0.6406 | 28.25 | 0.5428 | 0.2622 | -0.0094 | 1 / 3 of 4 | 0.680 |
| `encoder_local` | 1 | 0.6399 | 0.6399 | 22.65 | 0.5354 | 0.2594 | -0.0102 | 1 / 3 of 4 | 1.000 |
| `decoder_local` | 1 | 0.6385 | 0.6385 | 22.90 | 0.5075 | 0.0950 | -0.0115 | 0 / 4 of 4 | 0.794 |
| `local` | 1 | 0.6345 | 0.6345 | 26.15 | 0.4683 | 0.0663 | -0.0155 | 1 / 3 of 4 | 0.602 |

## isles / site_modality

Reference: `fedavg+ft`. All methods below cover the same 249 test cases.

| Method | Seeds | Dice | Lesion | HD95 (mm) | Site mean | Worst site | Δ vs ref | Sites better / worse | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `norm_local+ft` | 1 | 0.6549 | 0.6549 | 24.85 | 0.5856 | 0.3932 | +0.0033 | 2 / 2 of 4 | 1.000 |
| `out_local_1` | 1 | 0.6522 | 0.6522 | 26.32 | 0.5929 | 0.4150 | +0.0006 | 2 / 2 of 4 | 1.000 |
| `fedavg+ft` | 1 | 0.6516 | 0.6516 | 23.18 | 0.6086 | 0.4773 |  |  |  |
| `fedavg` | 1 | 0.6508 | 0.6508 | 22.13 | 0.5914 | 0.3903 | -0.0008 | 2 / 2 of 4 | 1.000 |
| `out_local_1+ft` | 1 | 0.6506 | 0.6506 | 24.90 | 0.5941 | 0.4242 | -0.0010 | 1 / 3 of 4 | 1.000 |
| `norm_local` | 1 | 0.6482 | 0.6482 | 25.78 | 0.5899 | 0.4000 | -0.0034 | 2 / 2 of 4 | 1.000 |
| `in_local_1` | 1 | 0.6457 | 0.6457 | 24.20 | 0.5250 | 0.1477 | -0.0059 | 1 / 3 of 4 | 1.000 |
| `in_local_1+ft` | 1 | 0.6381 | 0.6381 | 28.04 | 0.5173 | 0.1462 | -0.0135 | 0 / 4 of 4 | 0.105 |
| `encoder_local` | 1 | 0.6366 | 0.6366 | 23.28 | 0.5237 | 0.2168 | -0.0150 | 1 / 3 of 4 | 0.006 |
| `decoder_local` | 1 | 0.6310 | 0.6310 | 23.14 | 0.4971 | 0.0927 | -0.0206 | 0 / 4 of 4 | 9.8e-04 |
| `local` | 1 | 0.6283 | 0.6283 | 26.04 | 0.4761 | 0.0729 | -0.0233 | 0 / 4 of 4 | 0.003 |

## Best method per setting (complete methods only)

| Setting | Best | Dice | Reference |
| --- | --- | --: | --- |
| isles / modality | `fedavg+ft` | 0.6589 | `fedavg+ft` |
| isles / site | `norm_local` | 0.6599 | `fedavg+ft` |
| isles / site_modality | `norm_local+ft` | 0.6549 | `fedavg+ft` |
