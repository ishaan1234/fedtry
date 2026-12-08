# Results

91626 test predictions from 366 runs. Dice is the mean over WT, TC, ET unless named; HD95 is in mm. Seeds are averaged per case before any test. p: paired two-sided Wilcoxon on per-case Dice against the reference, Holm-corrected within each setting.

## brats / modality

Reference: `fedavg+ft`. All methods below cover the same 1251 test cases.

| Method | Seeds | Dice | WT | TC | ET | HD95 (mm) | Site mean | Worst site | Δ vs ref | Sites better / worse | p (Holm) |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `fedavg+ft` | 2 | 0.8034 | 0.8978 | 0.8038 | 0.7086 | 9.86 | 0.7464 | 0.3739 |  |  |  |
| `out_local_1+ft` | 2 | 0.8030 | 0.8972 | 0.8033 | 0.7086 | 9.72 | 0.7370 | 0.3162 | -0.0003 | 8 / 15 of 23 | 3.4e-04 |
| `norm_local+ft` | 2 | 0.8021 | 0.8978 | 0.8011 | 0.7073 | 9.57 | 0.7359 | 0.3719 | -0.0013 | 8 / 15 of 23 | 0.014 |
| `norm_local` | 2 | 0.8014 | 0.8959 | 0.8014 | 0.7069 | 10.06 | 0.7281 | 0.3349 | -0.0020 | 6 / 17 of 23 | 3.5e-04 |
| `norm_only_stem` | 1 | 0.7999 | 0.8935 | 0.8015 | 0.7047 | 9.75 | 0.7219 | 0.2637 | -0.0035 | 5 / 18 of 23 | 0.014 |
| `norm_only_dec4` | 1 | 0.7948 | 0.8911 | 0.7956 | 0.6977 | 10.03 | 0.6998 | 0.2299 | -0.0085 | 5 / 18 of 23 | 3.5e-10 |
| `out_local_1` | 2 | 0.7944 | 0.8912 | 0.7951 | 0.6969 | 10.18 | 0.6997 | 0.2041 | -0.0090 | 5 / 18 of 23 | 1.1e-16 |
| `in_local_1+ft` | 2 | 0.7939 | 0.8908 | 0.7914 | 0.6996 | 11.25 | 0.7067 | 0.3689 | -0.0095 | 5 / 18 of 23 | 3.0e-08 |
| `fedavg` | 2 | 0.7937 | 0.8897 | 0.7962 | 0.6951 | 11.06 | 0.6982 | 0.1707 | -0.0097 | 4 / 19 of 23 | 2.2e-13 |
| `in_local_1` | 2 | 0.7917 | 0.8887 | 0.7886 | 0.6978 | 11.34 | 0.6962 | 0.3637 | -0.0117 | 4 / 19 of 23 | 2.6e-13 |
| `encoder_local` | 2 | 0.7793 | 0.8790 | 0.7742 | 0.6846 | 13.35 | 0.6425 | 0.2858 | -0.0241 | 1 / 22 of 23 | 8.7e-16 |
| `decoder_local` | 2 | 0.7769 | 0.8757 | 0.7729 | 0.6821 | 14.49 | 0.6072 | 0.0939 | -0.0265 | 1 / 22 of 23 | 2.2e-24 |
| `local` | 2 | 0.7605 | 0.8547 | 0.7558 | 0.6711 | 17.36 | 0.5375 | 0.0345 | -0.0428 | 2 / 21 of 23 | 2.9e-17 |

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
| `norm_local` | 2 | 0.8876 | 0.9214 | 0.8929 | 0.8484 | 6.44 | 0.8243 | 0.5310 | -0.0018 | 4 / 19 of 23 | 6.6e-07 |
| `norm_only_stem` | 1 | 0.8872 | 0.9213 | 0.8930 | 0.8474 | 6.55 | 0.8243 | 0.5515 | -0.0021 | 5 / 18 of 23 | 4.4e-05 |
| `norm_only_dec4` | 1 | 0.8861 | 0.9212 | 0.8874 | 0.8497 | 6.81 | 0.8229 | 0.4779 | -0.0033 | 6 / 17 of 23 | 6.2e-06 |
| `fedavg` | 2 | 0.8856 | 0.9206 | 0.8829 | 0.8534 | 7.22 | 0.8263 | 0.5290 | -0.0037 | 7 / 16 of 23 | 2.0e-20 |
| `in_local_1` | 2 | 0.8796 | 0.9154 | 0.8840 | 0.8394 | 8.39 | 0.7918 | 0.4565 | -0.0098 | 0 / 23 of 23 | 2.0e-24 |
| `in_local_1+ft` | 2 | 0.8792 | 0.9145 | 0.8838 | 0.8394 | 8.39 | 0.7900 | 0.4816 | -0.0101 | 0 / 23 of 23 | 1.0e-27 |
| `decoder_local` | 2 | 0.8745 | 0.9086 | 0.8809 | 0.8339 | 10.21 | 0.7469 | 0.4287 | -0.0149 | 1 / 22 of 23 | 1.3e-24 |
| `encoder_local` | 2 | 0.8738 | 0.9089 | 0.8763 | 0.8361 | 9.65 | 0.7625 | 0.4014 | -0.0156 | 0 / 23 of 23 | 1.2e-31 |
| `local` | 2 | 0.8585 | 0.8956 | 0.8610 | 0.8188 | 12.82 | 0.6822 | 0.3865 | -0.0309 | 0 / 23 of 23 | 1.3e-35 |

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
| `norm_only_stem` | 1 | 0.7963 | 0.8940 | 0.7963 | 0.6986 | 11.00 | 0.6860 | 0.2800 | -0.0024 | 9 / 14 of 23 | 0.013 |
| `in_local_1+ft` | 2 | 0.7959 | 0.8938 | 0.7929 | 0.7011 | 11.58 | 0.6819 | 0.3503 | -0.0028 | 7 / 16 of 23 | 0.689 |
| `out_local_1+ft` | 2 | 0.7958 | 0.8942 | 0.7937 | 0.6996 | 10.90 | 0.6759 | 0.2120 | -0.0029 | 7 / 16 of 23 | 0.377 |
| `norm_local` | 2 | 0.7957 | 0.8944 | 0.7945 | 0.6982 | 11.37 | 0.6794 | 0.2667 | -0.0030 | 4 / 19 of 23 | 0.007 |
| `in_local_1` | 2 | 0.7945 | 0.8930 | 0.7918 | 0.6987 | 12.14 | 0.6741 | 0.3318 | -0.0042 | 4 / 19 of 23 | 0.428 |
| `encoder_local` | 2 | 0.7901 | 0.8891 | 0.7841 | 0.6972 | 13.27 | 0.6532 | 0.3670 | -0.0086 | 4 / 19 of 23 | 1.000 |
| `norm_only_dec4` | 1 | 0.7859 | 0.8861 | 0.7849 | 0.6867 | 11.32 | 0.6337 | 0.2043 | -0.0128 | 2 / 21 of 23 | 1.0e-07 |
| `out_local_1` | 2 | 0.7829 | 0.8816 | 0.7816 | 0.6855 | 11.58 | 0.6248 | 0.1774 | -0.0158 | 4 / 19 of 23 | 6.1e-14 |
| `fedavg` | 2 | 0.7804 | 0.8820 | 0.7801 | 0.6792 | 11.76 | 0.6315 | 0.1677 | -0.0183 | 3 / 20 of 23 | 3.1e-32 |
| `decoder_local` | 2 | 0.7749 | 0.8741 | 0.7692 | 0.6814 | 15.55 | 0.5805 | 0.0790 | -0.0238 | 1 / 22 of 23 | 1.2e-12 |
| `local` | 2 | 0.7704 | 0.8662 | 0.7649 | 0.6801 | 17.20 | 0.5511 | 0.0586 | -0.0283 | 2 / 21 of 23 | 0.002 |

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
