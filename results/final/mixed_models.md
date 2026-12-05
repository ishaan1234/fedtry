# Mixed-effects models

Outcomes are paired per test case and averaged over seeds; random intercept per hospital. Estimates are in Dice points (0-1 scale).

## Model 1: local head minus local stem, by setting

### brats (3753 case-setting pairs, 23 hospital groups)

Gap within each setting:

| Term | Estimate | 95% CI | p |
| --- | --: | --: | --: |
| site | +0.0088 | [-0.0167, +0.0343] | 0.500 |
| modality | +0.0011 | [-0.0244, +0.0266] | 0.931 |
| site_modality | -0.0132 | [-0.0387, +0.0123] | 0.311 |

Change relative to real hospitals with all sequences:

| Term | Estimate | 95% CI | p |
| --- | --: | --: | --: |
| modality | -0.0077 | [-0.0125, -0.0028] | 0.002 |
| site_modality | -0.0220 | [-0.0268, -0.0171] | 5.4e-19 |

### isles (747 case-setting pairs, 4 hospital groups)

Gap within each setting:

| Term | Estimate | 95% CI | p |
| --- | --: | --: | --: |
| site | +0.0574 | [-0.0209, +0.1356] | 0.151 |
| modality | +0.0361 | [-0.0422, +0.1143] | 0.366 |
| site_modality | +0.0448 | [-0.0334, +0.1230] | 0.262 |

Change relative to real hospitals with all sequences:

| Term | Estimate | 95% CI | p |
| --- | --: | --: | --: |
| modality | -0.0213 | [-0.0407, -0.0019] | 0.031 |
| site_modality | -0.0126 | [-0.0319, +0.0068] | 0.203 |

Only 4 hospital groups: the random intercept is poorly estimated; read these as case-level estimates.

### brats, with hospital size (Model 1b)

The gap concentrates in small hospitals, so it is estimated at 8 training cases, with its change per doubling of hospital size.

| Setting | Gap at 8 training cases | 95% CI | p | Slope per doubling | 95% CI | p |
| --- | --: | --: | --: | --: | --: | --: |
| site | +0.0396 | [+0.0121, +0.0670] | 0.005 | -0.0074 | [-0.0216, +0.0068] | 0.309 |
| modality | +0.0060 | [-0.0214, +0.0335] | 0.668 | -0.0008 | [-0.0150, +0.0134] | 0.915 |
| site_modality | -0.0496 | [-0.0771, -0.0222] | 4.0e-04 | +0.0097 | [-0.0044, +0.0239] | 0.178 |

Change in the gap at 8 training cases, relative to real hospitals with all sequences:

- modality: -0.0336 [-0.0437, -0.0234], p = 9.6e-11
- site_modality: -0.0892 [-0.0993, -0.0790], p = 2.5e-66

### kits (96 cases, 6 hospitals; CT only, so one setting)

| Term | Estimate | 95% CI | p |
| --- | --: | --: | --: |
| site | +0.0453 | [+0.0142, +0.0764] | 0.004 |

## Model 2: cost of each local block against hospital size

Slope = change in cost per doubling of the hospital's training cases (positive: the cost shrinks as hospitals grow).

### brats / site

| Kept local | Cost at 8 training cases | 95% CI | Slope per doubling | 95% CI | p (slope) |
| --- | --: | --: | --: | --: | --: |
| norm_local | -0.0204 | [-0.0328, -0.0081] | +0.0090 | [+0.0031, +0.0150] | 0.003 |
| out_local_1 | -0.0089 | [-0.0212, +0.0035] | +0.0067 | [+0.0007, +0.0126] | 0.028 |
| in_local_1 | -0.0501 | [-0.0625, -0.0378] | +0.0145 | [+0.0086, +0.0205] | 1.7e-06 |
| encoder_local | -0.0752 | [-0.0876, -0.0629] | +0.0195 | [+0.0136, +0.0255] | 1.4e-10 |
| decoder_local | -0.0799 | [-0.0923, -0.0676] | +0.0208 | [+0.0149, +0.0268] | 7.2e-12 |
| local | -0.1458 | [-0.1582, -0.1335] | +0.0333 | [+0.0274, +0.0393] | 5.7e-28 |

### brats / site_modality

| Kept local | Cost at 8 training cases | 95% CI | Slope per doubling | 95% CI | p (slope) |
| --- | --: | --: | --: | --: | --: |
| norm_local | -0.0263 | [-0.0496, -0.0031] | +0.0086 | [-0.0032, +0.0204] | 0.153 |
| out_local_1 | -0.0816 | [-0.1049, -0.0583] | +0.0194 | [+0.0076, +0.0312] | 0.001 |
| in_local_1 | -0.0337 | [-0.0570, -0.0104] | +0.0102 | [-0.0016, +0.0220] | 0.091 |
| encoder_local | -0.0655 | [-0.0888, -0.0422] | +0.0171 | [+0.0052, +0.0289] | 0.005 |
| decoder_local | -0.1144 | [-0.1377, -0.0912] | +0.0261 | [+0.0143, +0.0379] | 1.5e-05 |
| local | -0.1516 | [-0.1749, -0.1284] | +0.0340 | [+0.0222, +0.0459] | 1.6e-08 |

### kits / site

| Kept local | Cost at 8 training cases | 95% CI | Slope per doubling | 95% CI | p (slope) |
| --- | --: | --: | --: | --: | --: |
| norm_local | -0.0313 | [-0.0796, +0.0171] | +0.0171 | [-0.0582, +0.0923] | 0.657 |
| out_local_1 | +0.0025 | [-0.0459, +0.0509] | -0.0056 | [-0.0809, +0.0696] | 0.883 |
| in_local_1 | -0.0607 | [-0.1091, -0.0123] | +0.0353 | [-0.0399, +0.1106] | 0.357 |
| encoder_local | -0.2040 | [-0.2524, -0.1556] | +0.0957 | [+0.0205, +0.1710] | 0.013 |
| decoder_local | -0.1669 | [-0.2153, -0.1185] | +0.0441 | [-0.0311, +0.1194] | 0.251 |
| local | -0.2289 | [-0.2773, -0.1805] | +0.0913 | [+0.0160, +0.1666] | 0.017 |

