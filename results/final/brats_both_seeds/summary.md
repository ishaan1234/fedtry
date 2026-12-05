# Results

72861 test predictions from 291 runs. Dice is the mean over WT, TC, ET unless named; HD95 is in mm. Seeds are averaged per case before any test. p: paired two-sided Wilcoxon on per-case Dice against the reference, Holm-corrected within each setting.

## brats / modality

Reference: `fedavg+ft`. All methods below cover the same 1251 test cases.

| Method | Seeds | Dice | WT | TC | ET | HD95 (mm) | Site mean | Worst site | Δ vs ref | Sites better / worse | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `fedavg+ft` | 2 | 0.8034 | 0.8978 | 0.8038 | 0.7086 | 9.86 | 0.7464 | 0.3739 |  |  |  |
| `out_local_1+ft` | 2 | 0.8030 | 0.8972 | 0.8033 | 0.7086 | 9.72 | 0.7370 | 0.3162 | -0.0003 | 8 / 15 of 23 | 2.6e-04 |
| `norm_local+ft` | 2 | 0.8021 | 0.8978 | 0.8011 | 0.7073 | 9.57 | 0.7359 | 0.3719 | -0.0013 | 8 / 15 of 23 | 0.007 |
| `norm_local` | 2 | 0.8014 | 0.8959 | 0.8014 | 0.7069 | 10.06 | 0.7281 | 0.3349 | -0.0020 | 6 / 17 of 23 | 2.6e-04 |
| `out_local_1` | 2 | 0.7944 | 0.8912 | 0.7951 | 0.6969 | 10.18 | 0.6997 | 0.2041 | -0.0090 | 5 / 18 of 23 | 8.5e-17 |
| `in_local_1+ft` | 2 | 0.7939 | 0.8908 | 0.7914 | 0.6996 | 11.25 | 0.7067 | 0.3689 | -0.0095 | 5 / 18 of 23 | 2.4e-08 |
| `fedavg` | 2 | 0.7937 | 0.8897 | 0.7962 | 0.6951 | 11.06 | 0.6982 | 0.1707 | -0.0097 | 4 / 19 of 23 | 1.7e-13 |
| `in_local_1` | 2 | 0.7917 | 0.8887 | 0.7886 | 0.6978 | 11.34 | 0.6962 | 0.3637 | -0.0117 | 4 / 19 of 23 | 1.9e-13 |
| `encoder_local` | 1 | 0.7798 | 0.8800 | 0.7741 | 0.6854 | 13.51 | 0.6437 | 0.2872 | -0.0236 | 1 / 22 of 23 | 8.1e-15 |
| `decoder_local` | 1 | 0.7776 | 0.8750 | 0.7735 | 0.6842 | 14.43 | 0.6070 | 0.0955 | -0.0258 | 1 / 22 of 23 | 1.4e-19 |
| `local` | 1 | 0.7589 | 0.8538 | 0.7545 | 0.6686 | 17.40 | 0.5355 | 0.0358 | -0.0444 | 1 / 22 of 23 | 5.6e-19 |

Exploratory methods run on part of the folds only; each compared with the reference on its own cases (not rankable against the table above):

| Method | Cases | Seeds | Dice | Reference on same cases | Δ vs ref | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: |
| `bottleneck_local` | 259 | 1 | 0.7855 | 0.7968 | -0.0113 | 0.016 |
| `stem_head_local` | 259 | 1 | 0.7824 | 0.7968 | -0.0144 | 0.016 |

## brats / site

Reference: `fedavg+ft`. All methods below cover the same 1251 test cases.

| Method | Seeds | Dice | WT | TC | ET | HD95 (mm) | Site mean | Worst site | Δ vs ref | Sites better / worse | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `out_local_1+ft` | 2 | 0.8906 | 0.9229 | 0.8958 | 0.8530 | 6.12 | 0.8361 | 0.5417 | +0.0012 | 16 / 7 of 23 | 0.932 |
| `out_local_1` | 2 | 0.8900 | 0.9221 | 0.8940 | 0.8538 | 6.26 | 0.8342 | 0.5563 | +0.0006 | 13 / 10 of 23 | 0.006 |
| `fedavg+ft` | 2 | 0.8894 | 0.9223 | 0.8922 | 0.8536 | 6.56 | 0.8306 | 0.5390 |  |  |  |
| `norm_local+ft` | 2 | 0.8890 | 0.9220 | 0.8953 | 0.8495 | 6.38 | 0.8281 | 0.5337 | -0.0004 | 8 / 15 of 23 | 0.169 |
| `norm_local` | 2 | 0.8876 | 0.9214 | 0.8929 | 0.8484 | 6.44 | 0.8243 | 0.5310 | -0.0018 | 4 / 19 of 23 | 4.4e-07 |
| `fedavg` | 2 | 0.8856 | 0.9206 | 0.8829 | 0.8534 | 7.22 | 0.8263 | 0.5290 | -0.0037 | 7 / 16 of 23 | 1.4e-20 |
| `in_local_1` | 2 | 0.8796 | 0.9154 | 0.8840 | 0.8394 | 8.39 | 0.7918 | 0.4565 | -0.0098 | 0 / 23 of 23 | 1.7e-24 |
| `in_local_1+ft` | 2 | 0.8792 | 0.9145 | 0.8838 | 0.8394 | 8.39 | 0.7900 | 0.4816 | -0.0101 | 0 / 23 of 23 | 9.2e-28 |
| `decoder_local` | 1 | 0.8745 | 0.9089 | 0.8807 | 0.8338 | 10.07 | 0.7497 | 0.4415 | -0.0149 | 2 / 21 of 23 | 4.9e-27 |
| `encoder_local` | 1 | 0.8740 | 0.9095 | 0.8769 | 0.8355 | 9.96 | 0.7637 | 0.3627 | -0.0154 | 0 / 23 of 23 | 5.2e-22 |
| `local` | 1 | 0.8576 | 0.8953 | 0.8587 | 0.8189 | 13.03 | 0.6833 | 0.3690 | -0.0318 | 0 / 23 of 23 | 1.2e-38 |

Exploratory methods run on part of the folds only; each compared with the reference on its own cases (not rankable against the table above):

| Method | Cases | Seeds | Dice | Reference on same cases | Δ vs ref | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: |
| `bottleneck_local` | 259 | 1 | 0.8936 | 0.8914 | +0.0022 | 0.078 |
| `stem_head_local` | 259 | 1 | 0.8815 | 0.8914 | -0.0100 | 0.002 |

## brats / site_modality

Reference: `fedavg+ft`. All methods below cover the same 1251 test cases.

| Method | Seeds | Dice | WT | TC | ET | HD95 (mm) | Site mean | Worst site | Δ vs ref | Sites better / worse | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `fedavg+ft` | 2 | 0.7987 | 0.8976 | 0.7965 | 0.7020 | 10.41 | 0.6985 | 0.3271 |  |  |  |
| `norm_local+ft` | 2 | 0.7984 | 0.8977 | 0.7960 | 0.7014 | 10.83 | 0.6923 | 0.2412 | -0.0003 | 10 / 13 of 23 | 1.000 |
| `in_local_1+ft` | 2 | 0.7959 | 0.8938 | 0.7929 | 0.7011 | 11.58 | 0.6819 | 0.3503 | -0.0028 | 7 / 16 of 23 | 0.689 |
| `out_local_1+ft` | 2 | 0.7958 | 0.8942 | 0.7937 | 0.6996 | 10.90 | 0.6759 | 0.2120 | -0.0029 | 7 / 16 of 23 | 0.377 |
| `norm_local` | 2 | 0.7957 | 0.8944 | 0.7945 | 0.6982 | 11.37 | 0.6794 | 0.2667 | -0.0030 | 4 / 19 of 23 | 0.006 |
| `in_local_1` | 2 | 0.7945 | 0.8930 | 0.7918 | 0.6987 | 12.14 | 0.6741 | 0.3318 | -0.0042 | 4 / 19 of 23 | 0.428 |
| `encoder_local` | 1 | 0.7897 | 0.8890 | 0.7835 | 0.6966 | 13.27 | 0.6499 | 0.3595 | -0.0090 | 4 / 19 of 23 | 1.000 |
| `out_local_1` | 2 | 0.7829 | 0.8816 | 0.7816 | 0.6855 | 11.58 | 0.6248 | 0.1774 | -0.0158 | 4 / 19 of 23 | 5.0e-14 |
| `fedavg` | 2 | 0.7804 | 0.8820 | 0.7801 | 0.6792 | 11.76 | 0.6315 | 0.1677 | -0.0183 | 3 / 20 of 23 | 2.6e-32 |
| `decoder_local` | 1 | 0.7762 | 0.8724 | 0.7725 | 0.6837 | 15.63 | 0.5840 | 0.0788 | -0.0225 | 2 / 21 of 23 | 2.8e-09 |
| `local` | 1 | 0.7703 | 0.8662 | 0.7647 | 0.6800 | 16.90 | 0.5559 | 0.0692 | -0.0284 | 2 / 21 of 23 | 7.3e-05 |

Exploratory methods run on part of the folds only; each compared with the reference on its own cases (not rankable against the table above):

| Method | Cases | Seeds | Dice | Reference on same cases | Δ vs ref | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: |
| `bottleneck_local` | 259 | 1 | 0.7886 | 0.8086 | -0.0200 | 3.2e-04 |
| `stem_head_local` | 259 | 1 | 0.7985 | 0.8086 | -0.0101 | 0.064 |

## Best method per setting (complete methods only)

| Setting | Best | Dice | Reference |
| --- | --- | --: | --- |
| brats / modality | `fedavg+ft` | 0.8034 | `fedavg+ft` |
| brats / site | `out_local_1+ft` | 0.8906 | `fedavg+ft` |
| brats / site_modality | `fedavg+ft` | 0.7987 | `fedavg+ft` |
