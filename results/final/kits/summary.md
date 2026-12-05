# Results

11 method x setting cells, 1056 test predictions. Dice is the mean over Kidney, Tumor unless named. HD95 is in mm. p is a paired two-sided Wilcoxon test on per-case mean Dice against the reference, Holm-corrected within each setting.

## kits / site

Reference: `fedavg+ft`.

| Method | Cases | Dice | Kidney | Tumor | HD95 | Site mean | Worst site | Δ vs ref | Sites better / worse | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `fedavg` | 96 | 0.7344 | 0.9250 | 0.5438 | 33.17 | 0.7203 | 0.6326 | +0.0051 | 4 / 2 of 6 | 1.000 |
| `out_local_1` | 96 | 0.7296 | 0.9242 | 0.5350 | 31.10 | 0.7166 | 0.6266 | +0.0003 | 2 / 4 of 6 | 1.000 |
| `fedavg+ft` | 96 | 0.7293 | 0.9247 | 0.5340 | 41.45 | 0.7156 | 0.6347 |  |  |  |
| `out_local_1+ft` | 96 | 0.7285 | 0.9196 | 0.5374 | 32.13 | 0.7133 | 0.6225 | -0.0008 | 3 / 3 of 6 | 1.000 |
| `norm_local` | 96 | 0.7058 | 0.9156 | 0.4960 | 43.42 | 0.6884 | 0.5861 | -0.0235 | 1 / 5 of 6 | 0.046 |
| `norm_local+ft` | 96 | 0.6980 | 0.9091 | 0.4869 | 41.59 | 0.6841 | 0.5753 | -0.0313 | 0 / 6 of 6 | 0.004 |
| `in_local_1` | 96 | 0.6843 | 0.9030 | 0.4656 | 48.00 | 0.6635 | 0.5545 | -0.0450 | 0 / 6 of 6 | 7.8e-04 |
| `in_local_1+ft` | 96 | 0.6724 | 0.8988 | 0.4459 | 50.17 | 0.6497 | 0.5869 | -0.0570 | 0 / 6 of 6 | 8.2e-05 |
| `decoder_local` | 96 | 0.5819 | 0.8691 | 0.2948 | 69.41 | 0.5595 | 0.4468 | -0.1474 | 0 / 6 of 6 | 1.1e-10 |
| `encoder_local` | 96 | 0.5674 | 0.8536 | 0.2812 | 80.10 | 0.5350 | 0.4472 | -0.1619 | 0 / 6 of 6 | 3.1e-10 |
| `local` | 96 | 0.5405 | 0.8286 | 0.2524 | 76.06 | 0.5098 | 0.3901 | -0.1888 | 0 / 6 of 6 | 2.0e-11 |

## Best method per setting

| Setting | Best | Dice | Reference |
| --- | --- | --: | --- |
| kits / site | `fedavg` | 0.7344 | `fedavg+ft` |
