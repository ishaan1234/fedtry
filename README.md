<div align="center">

# Where to Personalize?

**Which parts of a 3D segmentation network should hospitals share in federated learning, and which should each keep for itself?**

*A controlled study across three public datasets: 23 brain-tumour hospitals, 6 kidney-CT hospitals and a multi-scanner stroke MRI set.*

</div>

---

## Main findings

1. **At small hospitals, the best place to personalize reverses with what differs between hospitals.**
   With real hospitals and all MRI sequences, keeping the output **head** local beats keeping the input **stem** local.
   When hospitals lack some sequences, the stem wins instead.

   | BraTS / FeTS 2022, hospital with 8 training cases | Local head − local stem (Dice) | 95% CI | p |
   | --- | --: | --: | --: |
   | Real hospitals, all four sequences | **+0.040** | [+0.012, +0.067] | 0.005 |
   | Shuffled hospitals, sequences missing | +0.006 | [−0.021, +0.034] | 0.67 |
   | Real hospitals, sequences missing | **−0.050** | [−0.077, −0.022] | 0.0004 |
   | Change, first to last row | −0.089 | [−0.099, −0.079] | 2.5 × 10⁻⁶⁶ |

   Mixed-effects model, two seeds, all 1,251 cases ([details](results/final/mixed_models.md)).
   The head wins at 22 of 23 hospitals in both seeds.
   The same direction holds on kidney CT (KiTS: +0.045, p = 0.004, all 6 hospitals) and stroke MRI (ISLES: +0.019, p = 0.01; the advantage shrinks when sequences are missing, p = 0.02).

2. **Personalizing large blocks costs small hospitals, and the cost shrinks as hospitals grow.**
   Estimated cost against FedAvg + fine-tuning at a hospital with 8 training cases (BraTS, real hospitals):
   whole model −0.146, decoder −0.080, encoder −0.075, stem −0.050, normalization −0.020, head −0.009 Dice.
   Every cost shrinks significantly with each doubling of hospital size. On KiTS, local encoder, decoder or whole model cost 0.17–0.23 Dice.

3. **FedAvg followed by local fine-tuning is never beaten.** No split, with or without fine-tuning, beats it reliably on any dataset.

4. **Hospitals holding a single MRI sequence are rescued cheaply.** A local stem or local normalization lifts them by 0.06–0.10 Dice over FedAvg, about as much as full fine-tuning.

The pipeline reproduces the published FeTS 2022 benchmark (Manthe et al., 2024) to within 0.003 Dice.
[What did not hold](docs/results.md#what-did-not-hold) is documented as carefully as what did.

![Per-hospital gap between a local head and a local stem](results/final/figures/fig1_head_vs_stem.png)
*Figure 1. Each dot is a hospital (BraTS, seed 0, five folds). With all sequences the head wins at 22 of 23 hospitals; with sequences missing the advantage disappears.*

![Cost of keeping each block local, by hospital size](results/final/figures/fig2_size_cost.png)
*Figure 2. Dice change against FedAvg + fine-tuning by hospital size. Large local blocks cost small hospitals up to 0.29 Dice and the two large hospitals almost nothing.*

## The question

Hospitals train one model together by exchanging weights, never scans. Each hospital can keep some layers private so the model fits its own scanners, patients and annotators. Published methods each pick one place to cut the network; this study tests them side by side.

🟦 shared  🟧 kept local at each hospital

| Split | stem | enc1 | enc2 | enc3 | bottleneck | dec1 | dec2 | dec3 | dec4 | head | Local weights |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | --: |
| `fedavg` | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 0% |
| `out_local_1` (head) | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟧 | <0.1% |
| `in_local_1` (stem) | 🟧 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 0.1% |
| `norm_local` (normalization layers) | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 0.1% |
| `decoder_local` | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 🟧 | 🟧 | 🟧 | 🟧 | 🟧 | 37% |
| `encoder_local` | 🟧 | 🟧 | 🟧 | 🟧 | 🟧 | 🟦 | 🟦 | 🟦 | 🟦 | 🟦 | 63% |
| `local` | 🟧 | 🟧 | 🟧 | 🟧 | 🟧 | 🟧 | 🟧 | 🟧 | 🟧 | 🟧 | 100% |

`norm_local` keeps only the normalization layers local, throughout the network. 18 splits in all are defined in [`pflseg/splits.py`](pflseg/splits.py); any split can be combined with 30 epochs of local fine-tuning (`+ft`).

## Datasets

| Dataset | Task | Hospitals | Inputs | Settings | Runs |
| --- | --- | --- | --- | --- | --: |
| [FeTS 2022](https://www.synapse.org/Synapse:syn54079892/wiki/626845) (BraTS 2021) | brain tumour, 3 nested regions | 23 real institutions, 4–511 cases | T1, T1ce, T2, FLAIR | all three | 291 (2 seeds) |
| [Fed-KiTS2019](https://owkin.github.io/FLamby/fed_kits19.html) (FLamby split) | kidney + tumour, CT | 6 real hospitals, 12–30 cases | CT | real hospitals | 55 |
| [ISLES 2022](https://zenodo.org/record/7153326) | stroke lesion, MRI | 4 scanner groups (no centre labels released) | DWI, ADC, FLAIR | all three | 165 |
| [HECKTOR 2025](https://hecktor25.grand-challenge.org/) | head-and-neck tumour, PET/CT | 8 centres | CT, PET | all three | pending access |

Settings: **real hospitals** (scanner, population and annotation differences); **shuffled hospitals with missing sequences** (only the sequences held differ); **real hospitals with missing sequences** (both). See [docs/datasets.md](docs/datasets.md) for access, preprocessing and caveats.

## Protocol

- **Network:** 3D U-Net (MONAI `DynUNet`, 22.6M parameters, five levels, instance normalization with learnable affine), as in Manthe et al.
- **Training:** 300 federated rounds, SGD (lr 0.01, ×0.995 per round, momentum 0.9), batch 4, 128³ patches, Dice + cross-entropy; validation every 10 rounds; each hospital keeps the round with its best validation Dice.
- **Evaluation:** five-fold cross-validation drawn inside each hospital, so every case is tested once; per-case Dice and HD95 on whole volumes.
- **Statistics:** paired Wilcoxon tests with Holm correction, tests weighting each hospital equally, and mixed-effects models with a random intercept per hospital.

## Controlled experiments (running)

| Experiment | Question | Runs | Status |
| --- | --- | --: | --- |
| [Injected difference](experiments/shift.txt) | Shuffle hospitals, then inject one difference: a hospital-specific intensity calibration (input side) or annotation style (output side). Does the best split follow where the difference enters the network? | 60 | running |
| [Hospital size](experiments/cap.txt) | Cap the two large hospitals at 5–80 training cases, rest unchanged. Is the cost of large local blocks caused by hospital size? | 75 | running |

`python scripts/experiment_tests.py` analyses both as runs arrive.

## Running it

On HiPerGator, once:

```bash
git clone https://github.com/ishaan1234/fedtry && cd fedtry
```

```bash
module load python && python -m venv env && source env/bin/activate
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128 && pip install -r requirements.txt
```

Then one command per grid; it downloads or preprocesses data if needed and submits a SLURM job array:

```bash
GRID=experiments/round2.txt bash run_all.sh
```

Finished runs are skipped and interrupted runs resume, so resubmitting is always safe; results push to GitHub as runs finish.
[docs/hipergator.md](docs/hipergator.md) covers every option, quotas, GPU types, troubleshooting and the full list of grids.

## Reproducing the analyses

| Script | Produces |
| --- | --- |
| `scripts/analyze.py --dataset brats` | per-setting tables with Holm-corrected tests ([BraTS](results/final/brats_both_seeds/summary.md), [KiTS](results/final/kits/summary.md), [ISLES](results/final/isles/summary.md)) |
| `scripts/key_tests.py` | hospital-level tests for the main claims ([output](results/final/key_tests.md)) |
| `scripts/mixed_models.py` | mixed-effects models ([output](results/final/mixed_models.md)) |
| `scripts/figures.py` | Figures 1 and 2 |
| `scripts/experiment_tests.py` | the two controlled experiments |
| `scripts/progress.py` | how far a grid has got, with an ETA |

`--tag` selects tagged runs (e.g. `--tag fg` for the KiTS rerun); untagged runs are the default.

## Repository layout

```
pflseg/        model, splits, partial averaging, data, datasets, injected shifts, training, evaluation
scripts/       preprocessing, analysis, figures, SLURM jobs, result upload
experiments/   grid files, one run per line (see experiments/README.md)
partitions/    hospital splits: FeTS 2022, FLamby's Fed-KiTS2019, published folds
results/       per-run outputs pushed from HiPerGator, and final tables and figures
docs/          results, datasets, HiPerGator operations
tests/         unit and end-to-end tests (python -m pytest -q tests)
```

## Citing the data

FeTS 2022 / BraTS 2021; Heller et al. (KiTS19) and du Terrail et al., NeurIPS 2022 (FLamby); Hernandez Petzsche et al., *Sci Data* 9, 762 (2022) (ISLES 2022); Saeed et al., arXiv:2509.00367 (HECKTOR 2025).
Partition files in `partitions/` come from [FeTS-AI/Challenge](https://github.com/FeTS-AI/Challenge), [FLamby](https://github.com/owkin/FLamby) (MIT), [MatthisManthe/Benchmark_FeTS2022](https://github.com/MatthisManthe/Benchmark_FeTS2022) and [ccarliu/FedMEPD](https://github.com/ccarliu/FedMEPD).
Raw images and preprocessed data never leave the compute cluster; only per-case scores and logs are in this repository.
