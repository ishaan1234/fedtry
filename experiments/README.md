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
| `shift.txt` | brats | 60 | shuffled hospitals + injected intensity or annotation shift, 2 strengths, 4 methods, folds 0–2, tag `shiftexp` | running |
| `cap.txt` | brats | 75 | the two large hospitals capped at 5–80 training cases, 5 methods, folds 0–2, tag `capexp` | running |
| `matched.txt` | brats | 30 | `norm_only_stem` vs `norm_only_dec4` (128 local parameters each) × 3 settings × 5 folds | queued |
| `modassign.txt` | brats | 48 | missing-sequence assignments with `--modality_seed` 1 and 2 × 2 settings × 4 methods × folds 0–2 | queued |
| `seed1_rest.txt` | brats | 45 | seed 1 for `local`, `encoder_local`, `decoder_local` × 3 settings × 5 folds | queued |

Tagged grids are excluded from the main tables; select them with `--tag`.
