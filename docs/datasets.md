# Datasets

| Dataset | Access | Licence | Where it goes on the cluster | Preprocessing |
| --- | --- | --- | --- | --- |
| FeTS 2022 (= BraTS 2021 training, 1,251 cases) | Synapse account and data request | challenge terms | `data/fets2022` | `scripts/prepare_fets.py` |
| KiTS19 (Fed-KiTS2019 subset, 96 cases) | clone https://github.com/neheller/kits19, run `python -m starter_code.get_imaging` | CC BY-NC-SA 4.0 | `data/kits19` | `scripts/prepare_kits.py` |
| ISLES 2022 (250 cases) | Zenodo record 7153326, open | CC BY 4.0 | unzip into `data/isles` | `scripts/prepare_isles.py` |
| HECKTOR 2025 (about 700 cases) | registration and signed agreement | agreement | `data/hecktor` | `scripts/prepare_hecktor.py` |
| MSD Task01 brain tumour | open | CC BY-SA 4.0 | `data/msd_task01` | used only for pipeline tests |

`run_all.sh` downloads FeTS 2022 when `SYNAPSE_AUTH_TOKEN` is set, and runs each dataset's preprocessing job once.

## FeTS 2022 / BraTS

- Hospitals: `partitions/fets2022/partitioning_1.csv`, 23 institutions with 4 to 511 cases.
- Brain crop, per-sequence z-score inside the brain, padding to at least 128³, float16 arrays.
- Labels 0, 1 (necrosis), 2 (oedema), 4 (enhancing); evaluated as whole tumour, tumour core, enhancing tumour.
- Missing-sequence settings: hospitals hold 4, 3, 2 or 1 sequences in turn (`pflseg.data.assign_modalities`, fixed seed); missing channels are zero-filled at training and test.

## KiTS19 (Fed-KiTS2019)

- Hospitals: FLamby's six hospitals with more than 10 labelled cases (`partitions/kits19/`), 12–30 cases each.
- KiTS19 NIfTI files store slices first with a permuted affine; SimpleITK reorients them to LPS.
- Body crop from CT alone (> −500 HU), 1.5 mm isotropic, CT clipped to [−79, 304] HU and scaled with fixed statistics (mean 101, sd 76.9), as nnU-Net does.
- Evaluated as kidney + tumour and tumour.
- Training uses foreground oversampling (a third of patches centred on kidney or tumour) and 10 local epochs per round; without them the first grid never found a tumour.

## ISLES 2022

- BIDS release in native space; the lesion mask is drawn on DWI. FLAIR is resampled onto a 1.5 mm grid built over the DWI brain, by scanner coordinates, without registration; it covers the DWI brain in all but 5 cases.
- Each sequence z-scored inside the brain.
- No centre labels are released. Cases are grouped by scanner model from the DICOM-derived JSON sidecars: 124 Philips 3T, 106 without metadata, 15 unknown 3T, 4 Siemens 3T, 1 Philips 3T (`--site_key vendor` groups by manufacturer instead). Treat ISLES "hospitals" as scanner groups.

## HECKTOR 2025

- Not yet obtained: the agreement must be signed by an authorised person of an organization, or the organizers must accept an individual researcher.
- Preprocessing is implemented and tested on synthetic PET/CT: CT and PET resampled to one 1 mm grid, a 200 × 200 × 310 mm head-and-neck box found from CT alone, and a report of any tumour falling outside the crop.
- The licence limits access to listed participants: the preprocessing job removes group access to the data folders, and per-case tumour volumes are never pushed to GitHub.
