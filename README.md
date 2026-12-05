<div align="center">

# Where to Personalize?

**Which parts of a 3D segmentation network should hospitals share in federated learning, and which should each keep for itself?**

*A controlled study across three public datasets: 23 brain-tumour hospitals, 6 kidney-CT hospitals and a multi-scanner stroke MRI set.*

</div>

---

## Main findings

1. **Where to personalize depends on what differs between hospitals.**
   With real hospitals and all MRI sequences, keeping the output **head** local beats keeping the input **stem** local.
   When the same hospitals also lack some sequences, the stem wins instead.

   | BraTS / FeTS 2022: local head − local stem (Dice) | All cases | At a hospital with 8 training cases |
   | --- | --: | --: |
   | Real hospitals, all four sequences | **+0.041** (p = 10⁻⁶) | **+0.047** (p = 10⁻⁹) |
   | Shuffled hospitals, sequences missing | +0.004 (p = 0.85) | +0.003 (p = 0.87) |
   | Real hospitals, sequences missing | **−0.049** (p = 0.02) | **−0.054** (p = 0.01) |
   | Change, first to last row, within each case | −0.091 (p = 2 × 10⁻⁴) | −0.101 (p = 2 × 10⁻⁵) |

   Mixed-effects models with one row per case, seeds averaged, random intercept per hospital ([details](results/final/mixed_models.md)).
   The head wins at 22 of 23 hospitals in each of two seeds. On kidney CT (KiTS) the head also wins at all 6 hospitals (+0.045, p = 0.004).
   On stroke MRI (ISLES) the head wins too, but the reversal with missing sequences does **not** replicate (change −0.013, p = 0.14).

2. **Personalizing large blocks costs small hospitals, and the cost shrinks as hospitals grow.**
   Cost against FedAvg + fine-tuning at a hospital with 8 training cases (BraTS, real hospitals):
   whole model −0.166, decoder −0.092, encoder −0.074, stem −0.043, normalization −0.007, head +0.004 (n.s.) Dice.
   The large-block costs shrink significantly with each doubling of hospital size. On KiTS, a local encoder, decoder or whole model costs small hospitals 0.17–0.23 Dice;
   on ISLES 0.12–0.21. Large hospitals are barely affected, so heavy personalization widens the gap between large and small hospitals.

3. **FedAvg followed by local fine-tuning is never reliably beaten.** On matched cases, the best alternatives (local head, with or without fine-tuning) are within 0.001 Dice of it.

4. **Hospitals holding a single MRI sequence are rescued cheaply.** A local stem or local normalization lifts them by 0.08–0.15 Dice over FedAvg, about as much as full fine-tuning.

5. **Personalizing little saves no communication; personalizing a lot hurts.** Head, stem and normalization splits still share about 100% of the weights each round. Only local encoders or decoders cut traffic (to 37% or 63%), and those are the splits that cost small hospitals most.

The pipeline reproduces the published FeTS 2022 benchmark (Manthe et al., 2024) to within 0.003 Dice.
[What did not hold](docs/results.md#what-did-not-hold), and the [corrections made after an external review](docs/results.md#corrections-after-review), are documented as carefully as what did.

![Per-hospital gap between a local head and a local stem](results/final/figures/fig1_head_vs_stem.png)
*Figure 1. Each dot is a hospital (BraTS, five folds, seeds averaged). With all sequences the head wins at 22 of 23 hospitals; with sequences missing it no longer does.*

![Cost of keeping each block local, by hospital size](results/final/figures/fig2_size_cost.png)
*Figure 2. Dice change against FedAvg + fine-tuning by hospital size. Large local blocks cost small hospitals up to about 0.3 Dice and the two large hospitals almost nothing.*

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

`norm_local` keeps only the normalization layers local, throughout the network. [`pflseg/splits.py`](pflseg/splits.py) defines 20 named splits (18 distinct: `encoder_local` = `in_local_5`, `decoder_local` = `out_local_5`), including a parameter-matched pair, `norm_only_stem` and `norm_only_dec4`, with exactly 128 local parameters each. Any split can be combined with 30 epochs of local fine-tuning (`+ft`). A local head has 99 parameters and a local stem 31,232, so the matched pair tests location with size held fixed.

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
- **Evaluation:** five-fold cross-validation drawn inside each hospital, so every case is tested once; per-case Dice and HD95 (mm) on whole volumes.
- **Statistics:** seeds averaged per case before testing; methods ranked only on identical case sets; paired Wilcoxon tests with Holm correction; tests weighting each hospital equally; mixed-effects models with one row per case and a random intercept per hospital.

## Experiments in progress

| Grid | Question | Runs |
| --- | --- | --: |
| [`shift.txt`](experiments/shift.txt) | Shuffle hospitals, then inject one difference: a hospital-specific intensity calibration (input side) or annotation style (output side). Does the best split follow where the difference enters the network? | 60 |
| [`cap.txt`](experiments/cap.txt) | Cap the two large hospitals at 5–80 training cases, rest unchanged. Is the cost of large local blocks caused by hospital size? | 75 |
| [`matched.txt`](experiments/matched.txt) | Normalization of the first block vs of the last decoder stage, 128 parameters each: does location matter when the number of local parameters is equal? | 30 |
| [`modassign.txt`](experiments/modassign.txt) | Two more random assignments of which hospital lacks which sequence: is the reversal a property of one draw? | 48 |
| [`seed1_rest.txt`](experiments/seed1_rest.txt) | Second seed for the local, encoder and decoder splits, so every main method has two seeds | 45 |

`python scripts/experiment_tests.py` analyses the first two as runs arrive.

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
