# Grid files

One run per line; each line holds the arguments to `python -m pflseg.train`.
Submit with `GRID=<file> [DATASET=<name>] bash run_all.sh`.

| File | Dataset | Runs | What | Status |
| --- | --- | --: | --- | --- |
| `pilot.txt` | brats | 30 | 10 methods × 3 settings, fold 0 | done |
| `round2.txt` | brats | 141 | folds 1–4, plus each split with fine-tuning on all folds | done |
| `seed1.txt` | brats | 120 | the 8 key methods again with training seed 1 | done |
| `full.txt` | brats | 285 | the original 18 splits + fine-tuning × 3 settings × 5 folds | not run (superseded by pilot + round 2) |
| `kits.txt` | kits | 55 | 11 methods × 5 folds, real hospitals; foreground oversampling, 10 local epochs, tag `fg` | done |
| `isles.txt` | isles | 165 | 11 methods × 3 settings × 5 folds | done |
| `hecktor.txt` | hecktor | 165 | 11 methods × 3 settings × 5 folds | waiting for data access |
| `shift.txt` | brats | 60 | shuffled hospitals + injected intensity or annotation shift, 2 strengths, 4 methods, folds 0–2, tag `shiftexp` | done |
| `cap.txt` | brats | 75 | the two large hospitals capped at 5–80 training cases, 5 methods, folds 0–2, tag `capexp` | done |
| `matched.txt` | brats | 30 | `norm_only_stem` vs `norm_only_dec4` (128 local parameters each) × 3 settings × 5 folds | done |
| `modassign.txt` | brats | 48 | missing-sequence assignments with `--modality_seed` 1 and 2 × 2 settings × 4 methods × folds 0–2 | done |
| `seed1_rest.txt` | brats | 45 | seed 1 for `local`, `encoder_local`, `decoder_local` × 3 settings × 5 folds | done |
| `round3.txt` | brats | 382 | the six grids below, concatenated in order of priority (capctl, playerfl, prefix for the two missing-sequence settings, fusion, arch, prefix for real hospitals, baselines) | 359 of 382 done |
| `capctl.txt` | brats | 42 | size caps with controls: capped hospitals keep their uncapped SGD steps, aggregation weight, or both (`--cap_control`); caps 5 and 20, folds 0–2, tag `capexp` | done |
| `playerfl.txt` | brats | 15 | PLayer-FL's one-epoch prefix rule × 3 settings × 5 folds | done |
| `prefix.txt` | brats | 105 | `out_local_2`–`4` and `6`–`9`, completing the prefix-only search space, × 3 settings × 5 folds | done |
| `fusion.txt` | brats | 60 | late-fusion network (`--fusion late`) × 6 splits incl. `fusion_local` × {site, site_modality} × 5 folds | done |
| `arch.txt` | brats | 100 | DynUNet + batch norm, SegResNet + batch norm (fedavg, fedavg+ft, norm_local = FedBN) and SegResNet + instance norm (fedavg+ft, norm, head, stem) × {site, site_modality} × 5 folds | done |
| `baselines.txt` | brats | 60 | FedProx (µ 0.01) + ft, Ditto (λ 0.1, 1), FedRep-style `out_local_1 --alternate`, centralized ± ft × {site, site_modality} × 5 folds | 37 of 60 done; sequences-missing Ditto λ=1, FedRep, centralized left |
| `isles_round3.txt` | isles | 75 | PLayer-FL × 3 settings, late fusion × 6 splits × 2 settings, 5 folds | done |
| `kits_round3.txt` | kits | 5 | PLayer-FL, 5 folds, tag `fg` | done |

Tagged grids are excluded from the main tables; select them with `--tag`. Runs with another network
(`--arch`, `--norm`, `--fusion`) carry a `model` column and are tabled separately by `scripts/analyze.py`.
