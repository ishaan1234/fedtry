# Mixed-effects models

One row per test case in every model (seeds averaged, settings and methods fitted separately, differences between settings taken within case). Random intercept per client; estimates in Dice points on a 0-1 scale. 'At 8 cases' = estimate for a client with 8 training cases; 'all cases' = intercept-only model (each case weighted, so large hospitals dominate).

## Model 1: local head minus local stem

### brats

| Setting | Cases | Clients | All cases | 95% CI | p | At 8 cases | 95% CI | p | Per doubling of size | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| site | 1251 | 23 | +0.0412 | [+0.0244, +0.0580] | 1.4e-06 | +0.0471 | [+0.0317, +0.0625] | 2.0e-09 | -0.0105 | [-0.0184, -0.0027] | 0.009 |
| modality | 1251 | 23 | +0.0035 | [-0.0327, +0.0398] | 0.849 | +0.0032 | [-0.0352, +0.0416] | 0.870 | +0.0006 | [-0.0195, +0.0208] | 0.950 |
| site_modality | 1251 | 23 | -0.0488 | [-0.0909, -0.0068] | 0.023 | -0.0543 | [-0.0978, -0.0108] | 0.014 | +0.0114 | [-0.0115, +0.0342] | 0.330 |

Model 1c: change in the gap, taken within each case (vs real hospitals, all sequences):

| Compared with | Cases | All cases | 95% CI | p | At 8 cases | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: | --: |
| site_modality | 1251 | -0.0909 | [-0.1380, -0.0437] | 1.6e-04 | -0.1014 | [-0.1479, -0.0548] | 2.0e-05 |
| modality (clients differ between settings; size of the real hospital) | 1251 | -0.0387 | [-0.0585, -0.0189] | 1.3e-04 | -0.0456 | [-0.0647, -0.0266] | 2.7e-06 |

### isles

| Setting | Cases | Clients | All cases | 95% CI | p | At 8 cases | 95% CI | p | Per doubling of size | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| site | 249 | 4 | +0.0690 | [-0.0228, +0.1607] | 0.141 | +0.1085 | [+0.0508, +0.1662] | 2.3e-04 | -0.0317 | [-0.0544, -0.0091] | 0.006 |
| modality | 249 | 4 | -0.0020 | [-0.0254, +0.0214] | 0.869 | +0.0081 | [-0.0482, +0.0643] | 0.779 | -0.0037 | [-0.0229, +0.0154] | 0.702 |
| site_modality | 249 | 4 | +0.0600 | [-0.0600, +0.1799] | 0.327 | +0.1128 | [+0.0118, +0.2139] | 0.029 | -0.0409 | [-0.0807, -0.0010] | 0.044 |

Model 1c: change in the gap, taken within each case (vs real hospitals, all sequences):

| Compared with | Cases | All cases | 95% CI | p | At 8 cases | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: | --: |
| site_modality | 249 | -0.0126 | [-0.0294, +0.0042] | 0.143 | -0.0211 | [-0.0779, +0.0357] | 0.467 |
| modality (clients differ between settings; size of the real hospital) | 248 | +0.0109 | not estimable |  | -0.0727 | [-0.1469, +0.0015] | 0.055 |

isles: only 4 client groups, so the random intercept is poorly estimated; treat these as case-level estimates.

### kits

| Setting | Cases | Clients | All cases | 95% CI | p | At 8 cases | 95% CI | p | Per doubling of size | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| site | 96 | 6 | +0.0453 | [+0.0142, +0.0764] | 0.004 | +0.0632 | [+0.0276, +0.0987] | 5.0e-04 | -0.0410 | [-0.0907, +0.0087] | 0.106 |

Model 1c: change in the gap, taken within each case (vs real hospitals, all sequences):

| Compared with | Cases | All cases | 95% CI | p | At 8 cases | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: | --: |

## Model 2: cost of each local block against FedAvg + fine-tuning

Fitted separately per method. Positive slope: the cost shrinks as clients grow.

### brats / site

| Kept local | Cases | At 8 cases | 95% CI | p | Per doubling of size | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: | --: |
| norm_local | 1251 | -0.0071 | [-0.0131, -0.0011] | 0.021 | +0.0011 | [-0.0018, +0.0040] | 0.446 |
| out_local_1 | 1251 | +0.0043 | [-0.0040, +0.0127] | 0.307 | -0.0006 | [-0.0047, +0.0035] | 0.771 |
| in_local_1 | 1251 | -0.0426 | [-0.0527, -0.0325] | 1.7e-16 | +0.0099 | [+0.0050, +0.0148] | 7.7e-05 |
| encoder_local | 1251 | -0.0741 | [-0.0889, -0.0592] | 1.2e-22 | +0.0186 | [+0.0112, +0.0259] | 7.4e-07 |
| decoder_local | 1251 | -0.0923 | [-0.1156, -0.0690] | 7.4e-15 | +0.0281 | [+0.0160, +0.0402] | 5.4e-06 |
| local | 1251 | -0.1656 | [-0.1945, -0.1367] | 2.5e-29 | +0.0450 | [+0.0301, +0.0600] | 3.5e-09 |

### brats / site_modality

| Kept local | Cases | At 8 cases | 95% CI | p | Per doubling of size | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: | --: |
| norm_local | 1251 | -0.0207 | [-0.0290, -0.0124] | 9.9e-07 | +0.0064 | [+0.0024, +0.0104] | 0.002 |
| out_local_1 | 1251 | -0.0820 | [-0.1242, -0.0398] | 1.4e-04 | +0.0190 | [-0.0032, +0.0413] | 0.094 |
| in_local_1 | 1251 | -0.0271 | [-0.0423, -0.0118] | 4.9e-04 | +0.0074 | [-0.0001, +0.0149] | 0.054 |
| encoder_local | 1251 | -0.0539 | [-0.0733, -0.0345] | 5.2e-08 | +0.0110 | [+0.0014, +0.0206] | 0.025 |
| decoder_local | 1251 | -0.1290 | [-0.1739, -0.0841] | 1.8e-08 | +0.0333 | [+0.0097, +0.0569] | 0.006 |
| local | 1251 | -0.1590 | [-0.1987, -0.1193] | 4.2e-15 | +0.0376 | [+0.0169, +0.0583] | 3.7e-04 |

### kits / site

| Kept local | Cases | At 8 cases | 95% CI | p | Per doubling of size | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: | --: |
| norm_local | 96 | -0.0313 | [-0.0619, -0.0007] | 0.045 | +0.0178 | [-0.0261, +0.0616] | 0.428 |
| out_local_1 | 96 | +0.0024 | [-0.0169, +0.0218] | 0.807 | -0.0048 | [-0.0329, +0.0233] | 0.736 |
| in_local_1 | 96 | -0.0511 | not estimable |  | +0.2259 | not estimable |  |
| encoder_local | 96 | -0.2040 | [-0.2557, -0.1524] | 1.0e-14 | +0.0964 | [+0.0234, +0.1694] | 0.010 |
| decoder_local | 96 | -0.1669 | [-0.2161, -0.1177] | 2.9e-11 | +0.0445 | [-0.0273, +0.1164] | 0.224 |
| local | 96 | -0.2280 | [-0.2883, -0.1677] | 1.3e-13 | +0.0888 | [-0.0053, +0.1828] | 0.064 |

### isles / site_modality

| Kept local | Cases | At 8 cases | 95% CI | p | Per doubling of size | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: | --: |
| norm_local | 249 | -0.0256 | [-0.0646, +0.0135] | 0.199 | +0.0085 | [-0.0066, +0.0235] | 0.269 |
| out_local_1 | 249 | -0.0198 | [-0.0566, +0.0170] | 0.293 | +0.0069 | [-0.0049, +0.0187] | 0.252 |
| in_local_1 | 249 | -0.1456 | [-0.2648, -0.0264] | 0.017 | +0.0538 | [+0.0062, +0.1014] | 0.027 |
| encoder_local | 249 | -0.1156 | [-0.1661, -0.0651] | 7.2e-06 | +0.0343 | [+0.0173, +0.0512] | 7.6e-05 |
| decoder_local | 249 | -0.1823 | [-0.3055, -0.0590] | 0.004 | +0.0614 | [+0.0122, +0.1106] | 0.014 |
| local | 249 | -0.2053 | [-0.2920, -0.1186] | 3.5e-06 | +0.0654 | [+0.0315, +0.0993] | 1.5e-04 |

