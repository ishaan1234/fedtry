# Network controls: fusion point, architecture, normalization

Cells: mean per-case Dice difference (paired Wilcoxon p; hospitals where the first method is better / hospitals). Seed 0 for every network. Only cases that both methods were tested on.

## brats / site

| Network | FedAvg+ft Dice | head − stem | norm − FedAvg | norm − FedAvg+ft | head − FedAvg+ft | stem − FedAvg+ft | fusion − FedAvg+ft | fusion − stem |
| --- | --: | --- | --- | --- | --- | --- | --- | --- |
| dynunet | 0.8887 | +0.0111 (1.0e-19; 22/23) | +0.0029 (1.8e-06; 11/23) | -0.0011 (0.002; 3/23) | +0.0022 (0.975; 13/23) | -0.0089 (3.1e-19; 1/23) |  |  |
| dynunet-late | 0.8949 | +0.0059 (3.1e-12; 21/23) | +0.0038 (2.5e-05; 11/23) | -0.0026 (0.006; 8/23) | -0.0010 (2.4e-04; 9/23) | -0.0069 (5.0e-27; 1/23) | -0.0037 (1.3e-10; 4/23) | +0.0033 (1.4e-06; 18/23) |
| dynunet-bn | 0.8909 |  | +0.0012 (0.034; 7/23) | -0.0029 (1.6e-10; 2/23) |  |  |  |  |
| segresnet | 0.9026 | +0.0075 (1.4e-06; 20/23) |  | -0.0037 (1.2e-07; 6/23) | -0.0013 (1.3e-08; 6/23) | -0.0088 (3.2e-16; 1/23) |  |  |
| segresnet-bn | 0.9014 |  | +0.0009 (0.180; 8/23) | -0.0042 (3.0e-10; 4/23) |  |  |  |  |

Change of each contrast against the study network (same cases, within case):

| Network | head − stem | norm − FedAvg | norm − FedAvg+ft | head − FedAvg+ft | stem − FedAvg+ft | fusion − FedAvg+ft | fusion − stem |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dynunet-late − dynunet | -0.0052 (0.002; 3/23) | +0.0009 (0.320; 12/23) | -0.0016 (0.557; 12/23) | -0.0033 (0.002; 8/23) | +0.0020 (0.149; 16/23) |  |  |
| dynunet-bn − dynunet |  | -0.0017 (0.040; 10/23) | -0.0018 (0.014; 6/23) |  |  |  |  |
| segresnet − dynunet | -0.0036 (1.1e-06; 4/23) |  | -0.0026 (0.018; 11/23) | -0.0035 (4.4e-06; 7/23) | +0.0001 (0.003; 15/23) |  |  |
| segresnet-bn − dynunet |  | -0.0020 (0.021; 8/23) | -0.0031 (0.010; 10/23) |  |  |  |  |

## brats / site_modality

| Network | FedAvg+ft Dice | head − stem | norm − FedAvg | norm − FedAvg+ft | head − FedAvg+ft | stem − FedAvg+ft | fusion − FedAvg+ft | fusion − stem |
| --- | --: | --- | --- | --- | --- | --- | --- | --- |
| dynunet | 0.7973 | -0.0099 (7.9e-05; 11/23) | +0.0152 (3.3e-14; 15/23) | -0.0005 (0.135; 5/23) | -0.0131 (1.9e-07; 6/23) | -0.0032 (0.224; 5/23) |  |  |
| dynunet-late | 0.8111 | -0.0063 (9.0e-06; 12/23) | +0.0099 (4.1e-10; 17/23) | -0.0045 (2.2e-04; 4/23) | -0.0104 (1.2e-11; 2/23) | -0.0041 (0.148; 5/23) | -0.0027 (5.8e-04; 5/23) | +0.0013 (0.164; 15/23) |
| dynunet-bn | 0.7912 |  | +0.0561 (2.2e-94; 21/23) | +0.0056 (0.556; 12/23) |  |  |  |  |
| segresnet | 0.8183 | -0.0083 (0.058; 10/23) |  | -0.0032 (3.4e-05; 5/23) | -0.0115 (3.9e-06; 5/23) | -0.0031 (0.006; 5/23) |  |  |
| segresnet-bn | 0.8197 |  | +0.0314 (4.0e-45; 18/23) | -0.0067 (4.6e-07; 7/23) |  |  |  |  |

Change of each contrast against the study network (same cases, within case):

| Network | head − stem | norm − FedAvg | norm − FedAvg+ft | head − FedAvg+ft | stem − FedAvg+ft | fusion − FedAvg+ft | fusion − stem |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dynunet-late − dynunet | +0.0035 (0.621; 7/23) | -0.0053 (0.073; 10/23) | -0.0040 (0.153; 10/23) | +0.0027 (0.811; 11/23) | -0.0009 (0.540; 13/23) |  |  |
| dynunet-bn − dynunet |  | +0.0409 (2.4e-63; 19/23) | +0.0061 (0.162; 18/23) |  |  |  |  |
| segresnet − dynunet | +0.0016 (0.206; 8/23) |  | -0.0027 (0.044; 12/23) | +0.0016 (0.644; 12/23) | +0.0001 (0.784; 12/23) |  |  |
| segresnet-bn − dynunet |  | +0.0162 (4.0e-15; 16/23) | -0.0062 (0.124; 10/23) |  |  |  |  |

## brats: change from all sequences (site) to sequences missing (site_modality)

Same hospitals and cases in both settings; within-case change of each contrast.

| Network | head − stem | norm − FedAvg | norm − FedAvg+ft | head − FedAvg+ft | stem − FedAvg+ft | fusion − FedAvg+ft | fusion − stem |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dynunet | -0.0210 (1.3e-14; 5/23) | +0.0123 (2.1e-06; 14/23) | +0.0006 (0.752; 7/23) | -0.0153 (2.4e-07; 7/23) | +0.0057 (9.6e-04; 14/23) |  |  |
| dynunet-late | -0.0122 (6.4e-10; 4/23) | +0.0061 (0.030; 15/23) | -0.0019 (0.039; 8/23) | -0.0094 (3.5e-04; 6/23) | +0.0028 (0.001; 10/23) | +0.0009 (0.659; 11/23) | -0.0019 (0.008; 13/23) |
| dynunet-bn |  | +0.0549 (1.3e-80; 22/23) | +0.0085 (0.002; 14/23) |  |  |  |  |
| segresnet | -0.0158 (1.2e-04; 7/23) |  | +0.0005 (0.416; 9/23) | -0.0101 (0.016; 8/23) | +0.0057 (0.180; 14/23) |  |  |
| segresnet-bn |  | +0.0305 (2.0e-37; 18/23) | -0.0025 (0.680; 9/23) |  |  |  |  |

## isles / site

| Network | FedAvg+ft Dice | head − stem | norm − FedAvg | norm − FedAvg+ft | head − FedAvg+ft | stem − FedAvg+ft | fusion − FedAvg+ft | fusion − stem |
| --- | --: | --- | --- | --- | --- | --- | --- | --- |
| dynunet | 0.6500 | +0.0191 (0.010; 4/4) | +0.0027 (0.072; 2/4) | +0.0099 (0.297; 2/4) | +0.0097 (0.749; 3/4) | -0.0094 (0.076; 1/4) |  |  |
| dynunet-late | 0.6895 | +0.0096 (0.646; 3/4) | -0.0099 (0.274; 0/4) | -0.0017 (0.754; 3/4) | -0.0042 (0.611; 3/4) | -0.0139 (0.215; 0/4) | -0.0112 (0.146; 1/4) | +0.0027 (0.896; 3/4) |

Change of each contrast against the study network (same cases, within case):

| Network | head − stem | norm − FedAvg | norm − FedAvg+ft | head − FedAvg+ft | stem − FedAvg+ft | fusion − FedAvg+ft | fusion − stem |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dynunet-late − dynunet | -0.0095 (0.249; 3/4) | -0.0126 (0.072; 2/4) | -0.0116 (0.111; 2/4) | -0.0139 (0.528; 2/4) | -0.0044 (0.899; 2/4) |  |  |

## isles / site_modality

| Network | FedAvg+ft Dice | head − stem | norm − FedAvg | norm − FedAvg+ft | head − FedAvg+ft | stem − FedAvg+ft | fusion − FedAvg+ft | fusion − stem |
| --- | --: | --- | --- | --- | --- | --- | --- | --- |
| dynunet | 0.6516 | +0.0065 (0.870; 3/4) | -0.0026 (0.591; 2/4) | -0.0034 (0.834; 2/4) | +0.0006 (0.172; 2/4) | -0.0059 (0.535; 1/4) |  |  |
| dynunet-late | 0.6598 | -0.0019 (0.539; 2/4) | -0.0037 (0.884; 1/4) | +0.0072 (0.216; 2/4) | +0.0043 (0.207; 2/4) | +0.0062 (0.540; 2/4) | +0.0034 (0.533; 3/4) | -0.0028 (0.846; 2/4) |

Change of each contrast against the study network (same cases, within case):

| Network | head − stem | norm − FedAvg | norm − FedAvg+ft | head − FedAvg+ft | stem − FedAvg+ft | fusion − FedAvg+ft | fusion − stem |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dynunet-late − dynunet | -0.0084 (0.864; 1/4) | -0.0010 (0.901; 1/4) | +0.0106 (0.264; 2/4) | +0.0037 (0.175; 2/4) | +0.0121 (0.842; 3/4) |  |  |

## isles: change from all sequences (site) to sequences missing (site_modality)

Same hospitals and cases in both settings; within-case change of each contrast.

| Network | head − stem | norm − FedAvg | norm − FedAvg+ft | head − FedAvg+ft | stem − FedAvg+ft | fusion − FedAvg+ft | fusion − stem |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dynunet | -0.0126 (0.022; 1/4) | -0.0053 (0.434; 2/4) | -0.0133 (0.069; 1/4) | -0.0091 (0.226; 0/4) | +0.0035 (0.302; 3/4) |  |  |
| dynunet-late | -0.0115 (0.797; 1/4) | +0.0063 (0.686; 2/4) | +0.0090 (0.353; 2/4) | +0.0086 (0.323; 2/4) | +0.0201 (0.264; 4/4) | +0.0146 (0.141; 3/4) | -0.0055 (0.699; 2/4) |

