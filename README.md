<div align="center">

# When, Where, and Why to Personalize

**Reconciling conflicting findings in federated medical image segmentation: which parts of a 3D network should hospitals share, which should each keep, and when does keeping any of it local during federated training pay off?**

*A controlled study across three public datasets (23 brain-tumour hospitals, 6 kidney-CT hospitals, a multi-scanner stroke MRI set) that varies one factor at a time: where the network is personalized, how much data a hospital has, which sequences it holds, and how the network fuses them.*

</div>

---

## Main findings

Local fine-tuning is itself personalization. What this study questions is personalization *during federated training* (keeping blocks local while the rest is averaged), measured against FedAvg followed by local fine-tuning.

1. **The preferred location depends on what differs between hospitals.**
   With real hospitals and all MRI sequences, keeping the output **head** local beats keeping the input **stem** local.
   When the same hospitals also lack some sequences, the head's advantage disappears; in the main draw of who lacks what, the stem wins.

   | BraTS / FeTS 2022: local head − local stem (Dice) | All cases | At a hospital with 8 training cases |
   | --- | --: | --: |
   | Real hospitals, all four sequences | **+0.041** (p = 10⁻⁶) | **+0.047** (p = 10⁻⁹) |
   | Shuffled hospitals, sequences missing | +0.004 (p = 0.85) | +0.003 (p = 0.87) |
   | Real hospitals, sequences missing | **−0.049** (p = 0.02) | **−0.054** (p = 0.01) |
   | Change, first to last row, within each case | −0.091 (p = 2 × 10⁻⁴) | −0.101 (p = 2 × 10⁻⁵) |

   Mixed-effects models with one row per case, seeds averaged, random intercept per hospital ([details](results/final/mixed_models.md)).
   The head wins at 22 of 23 hospitals in each of two seeds. On kidney CT (KiTS) the head also wins at all 6 hospitals (+0.045, p = 0.004).
   On stroke MRI (ISLES) the head wins too, but the reversal with missing sequences does **not** replicate (change −0.013, p = 0.14).
   Two more random draws of which hospital lacks which sequence (folds 0–2) confirm the loss of the head's advantage in every draw (within-case change at 8 cases −0.095, −0.067, −0.040; p ≤ 0.014). Whether the stem then wins outright depends on the draw (−0.038, −0.011, +0.017; none significant on three folds). The robust claim is that missing sequences remove the head's advantage, not that they reverse it.

2. **Extensive block personalization can disproportionately harm data-scarce hospitals.** The cost shrinks as hospitals grow.
   Cost against FedAvg + fine-tuning at a hospital with 8 training cases (BraTS, real hospitals):
   whole model −0.167, decoder −0.096, encoder −0.075, stem −0.043, normalization −0.007, head +0.004 (n.s.) Dice.
   The large-block costs shrink significantly with each doubling of hospital size. On KiTS, a local encoder, decoder or whole model costs small hospitals 0.17–0.23 Dice;
   on ISLES 0.12–0.21 (dataset-specific estimates with confidence intervals in [mixed_models.md](results/final/mixed_models.md)). Large hospitals are barely affected, so heavy personalization widens the gap between large and small hospitals.
   **Size is a cause, not only a correlate.** Capping the two largest hospitals at 5 training cases, with the rest of the federation unchanged, makes a local model cost them 0.125 Dice and a local decoder 0.084 more than it does uncapped (within case, p < 10⁻⁷⁰). A local head or normalization costs at most 0.006, and at 20 or more cases nothing costs more than 0.01. Capping also cuts a hospital's SGD steps and aggregation weight; runs that hold those fixed are queued (`capctl.txt`).
   That data scarcity limits personalization is known in other settings (e.g. fine-tuning in [federated multiple-sclerosis prognosis, *npj Digital Medicine* 2025](https://www.nature.com/articles/s41746-025-01788-8)); the contribution here is how the cost depends jointly on personalization depth, hospital size and sequence availability in segmentation.

3. **The partial-personalization methods evaluated show no consistent advantage over FedAvg followed by local fine-tuning** on the real data. On matched cases, the best alternatives (local head, with or without fine-tuning) are within 0.001 Dice of it. The one exception is an injected annotation-style difference (finding 6).

4. **Hospitals holding a single MRI sequence are rescued cheaply.** A local stem or local normalization lifts them by 0.08–0.15 Dice over FedAvg, about as much as full fine-tuning.

5. **Personalizing little saves no communication; personalizing a lot hurts.** Head, stem and normalization splits still share about 100% of the weights each round. Only local encoders or decoders cut traffic (to 37% or 63%), and those are the splits that cost small hospitals most.

6. **Location matters with size held fixed, but "input side vs output side" is not the rule.**
   - *Matched pair:* with exactly 128 local parameters each, local normalization in the first block beats local normalization in the last decoder stage in every setting. The advantage grows when sequences are missing: +0.001 (p = 0.02), then +0.005 (p = 2 × 10⁻⁶) with shuffled hospitals, then +0.010 (p = 3 × 10⁻⁵, 18 of 23 hospitals) with real hospitals.
   - *Injected differences* (hospitals shuffled, one difference added): a hospital-specific intensity calibration erodes the head's advantage, as predicted (head − stem +0.014 → +0.001). A hospital-specific annotation style (labels dilated or eroded) was predicted to favour the head and instead **reverses** the gap (−0.018 and −0.032). The stem and normalization layers absorb it and beat FedAvg + fine-tuning by 0.020 (p < 10⁻³²). That is the only condition in the study where personalization during training beats fine-tuning.
   - *Likely explanation, not yet tested:* what matters is whether the local block can represent the hospital's difference. A 99-parameter 1×1×1 head cannot dilate a boundary, while full-resolution 3×3×3 convolutions on the skip path can. Which end of the network the block sits at matters less.

7. **Size hurts through both less information and fewer training steps.** Capping the two large hospitals at 5 cases costs a local model 0.127 Dice. With the capped hospitals' training steps and aggregation weight held at their uncapped values, the cost is still 0.055 (decoder 0.046; p < 10⁻⁴⁸): about half of it is fewer optimizer steps, the rest is missing information. A local head or normalization stays within 0.010.

8. **PLayer-FL is limited by its rule with all sequences and by its search space with sequences missing.** It always keeps the last decoder stage and head local (`out_local_2`). With all sequences, that is 0.009 Dice worse than the best prefix split chosen on validation (the head alone; p = 2 × 10⁻⁷), which is also the best split overall. With sequences missing, it matches the best prefix split, but the best split overall is not a prefix (normalization or stem): +0.0115 over the best prefix split (p = 2 × 10⁻⁴) and +0.007 over PLayer-FL (p = 0.04). FedAvg + fine-tuning beats PLayer-FL in all three settings (by 0.007–0.010).

9. **The fusion point changes how much location matters, not where.** One encoder per sequence (late fusion, same size) raises Dice (FedAvg + ft +0.006 with all sequences, +0.014 with sequences missing). The head still beats the stem with all sequences and loses to it with sequences missing, but the within-case shift halves (−0.021 → −0.012). Keeping the new fusion block local does not beat FedAvg + ft (−0.003 to −0.004). The hypothesis that personalization moves to the fusion stage is not supported.

10. **True FedBN rescues batch-norm FedAvg, not fine-tuning.** With batch norm and sequences missing, keeping normalization local (running statistics included) beats FedAvg by 0.056 (DynUNet, 21/23 hospitals, p = 2 × 10⁻⁹⁴) and 0.031 (SegResNet), but not FedAvg + ft (+0.006, n.s.; −0.007). With all sequences it adds ≤ 0.001 over FedAvg. "FedBN is best" holds against FedAvg, which is how FL-MedSegBench compares it, not against fine-tuning. On SegResNet the head/stem shift replicates (+0.0075 → −0.0083; within-case −0.016, p = 10⁻⁴).

11. **Baselines and the ceiling.** No baseline beats FedAvg + ft. With all sequences: FedProx + ft ties it, FedRep-style alternating updates +0.001 (n.s.), Ditto −0.0005 (λ = 1) and −0.006 (λ = 0.1), PLayer-FL −0.008. With sequences missing: Ditto λ = 1 +0.001 (n.s.), FedProx + ft −0.001 (n.s.), Ditto λ = 0.1 −0.006, PLayer-FL −0.009, FedRep-style −0.019 (it keeps the head local, the wrong place when sequences are missing). Pooling all data centrally beats FedAvg + ft by 0.011 with all sequences (23/23 hospitals) and by 0.020 with sequences missing (22/23): that is the room federated training leaves, and no personalization method here closes any of it.

The pipeline reproduces the published FeTS 2022 benchmark (Manthe et al., 2024) to within 0.003 Dice.
[What did not hold](docs/results.md#what-did-not-hold), and the [corrections made after an external review](docs/results.md#corrections-after-review), are documented as carefully as what did.

![Per-hospital gap between a local head and a local stem](results/final/figures/fig1_head_vs_stem.png)
*Figure 1. Each dot is a hospital (BraTS, five folds, seeds averaged). With all sequences the head wins at 22 of 23 hospitals; with sequences missing it no longer does.*

![Cost of keeping each block local, by hospital size](results/final/figures/fig2_size_cost.png)
*Figure 2. Dice change against FedAvg + fine-tuning by hospital size. Large local blocks cost small hospitals up to about 0.3 Dice and the two large hospitals almost nothing.*

## How this relates to recent work

| | [PLayer-FL](https://arxiv.org/abs/2502.08829) (MLSys 2026) | [FL-MedSegBench](https://arxiv.org/abs/2603.11659) (2026) | This study |
| --- | --- | --- | --- |
| Goal | choose which layers to federate | benchmark FL algorithms | explain when and where personalization pays |
| Personalization location | chosen by a one-epoch rule, **prefix only** (first layers federated, rest local) | fixed by each method | controlled variable, any block |
| FeTS hospitals | — (classification) | 9 (sites with ≤ 30 patients excluded) | all 23, including 4–30-case sites |
| Missing sequences | — | not a factor | explicit factor |
| Hospital size | — | not manipulated | capped experimentally |
| FedAvg + local fine-tuning | — | not among its 13 methods | primary reference |

- **PLayer-FL** can only keep a *suffix* of the network local, so it cannot select stem, normalization or stem+head personalization. We compare its own choice, the best of all 11 prefix splits and the best split overall, each chosen on validation ([table](results/final/prefix_space.md)). Result (finding 8): with all sequences its rule picks a worse prefix; with sequences missing its search space excludes the best splits.
- **FL-MedSegBench** reports FedBN as consistently strong. Batch-norm DynUNet and SegResNet test true FedBN, with running statistics kept local ([controls](results/final/controls.md)). Result (finding 10): FedBN beats FedAvg, by a lot with sequences missing, but not FedAvg + fine-tuning, which FL-MedSegBench does not run. FedRep, Ditto and FedProx are baselines in their own right; FedRep is not one of FL-MedSegBench's methods.
- **[BLOSSOM](https://arxiv.org/abs/2603.27552)** and **[FedMEPD](https://github.com/ccarliu/FedMEPD)** encode each modality separately and personalize fusion or decoding; our network fuses sequences at its first convolution. A late-fusion version of the same network tested whether the best place to personalize moves with the fusion point. It does not (finding 9): late fusion halves the effect of missing sequences on where to personalize, and the fusion block is not a better place.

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

`norm_local` keeps only the normalization layers local, throughout the network. [`pflseg/splits.py`](pflseg/splits.py) defines 25 named splits (22 distinct on DynUNet: `encoder_local` = `in_local_5`, `decoder_local` = `out_local_5`, and `fusion_local` exists only in the late-fusion network). They include the full prefix space (`fedavg`, `out_local_1`–`out_local_9`, `local`) and a parameter-matched pair, `norm_only_stem` and `norm_only_dec4`, with exactly 128 local parameters each. Any split can be combined with 30 epochs of local fine-tuning (`+ft`). A local head has 99 parameters and a local stem 31,232, so the matched pair tests location with size held fixed.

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

## Experiments

Finished (analysed in [`experiments.md`](results/final/experiments/experiments.md)):

| Grid | Question | Runs |
| --- | --- | --: |
| [`shift.txt`](experiments/shift.txt) | Shuffle hospitals, then inject one difference: a hospital-specific intensity calibration (input side) or annotation style (output side). Does the best split follow where the difference enters the network? | 60 |
| [`cap.txt`](experiments/cap.txt) | Cap the two large hospitals at 5–80 training cases, rest unchanged. Is the cost of large local blocks caused by hospital size? | 75 |
| [`matched.txt`](experiments/matched.txt) | Normalization of the first block vs of the last decoder stage, 128 parameters each: does location matter when the number of local parameters is equal? | 30 |
| [`modassign.txt`](experiments/modassign.txt) | Two more random assignments of which hospital lacks which sequence: is the reversal a property of one draw? | 48 |
| [`seed1_rest.txt`](experiments/seed1_rest.txt) | Second seed for the local, encoder and decoder splits, so every main method has two seeds | 45 |

Queued, in order of priority (all in [`round3.txt`](experiments/round3.txt), 382 BraTS runs, plus [`isles_round3.txt`](experiments/isles_round3.txt) and [`kits_round3.txt`](experiments/kits_round3.txt)):

| Grid | Question | Runs |
| --- | --- | --: |
| [`capctl.txt`](experiments/capctl.txt) | Capping a hospital cuts its data, its SGD steps per round and its aggregation weight at once. Keep the steps, the weight, or both at their uncapped values: is the cost caused by the missing information? | 42 |
| [`playerfl.txt`](experiments/playerfl.txt) | PLayer-FL's own choice (one-epoch rule, threshold 2; the choice at 1.5, 3 and 5 is recorded) | 15 (+15 ISLES, 5 KiTS) |
| [`prefix.txt`](experiments/prefix.txt) | The rest of PLayer-FL's search space (`out_local_2`–`4`, `6`–`9`), so the best prefix split is known | 105 |
| [`fusion.txt`](experiments/fusion.txt) | Same network with one half-width encoder per sequence and a learned fusion block at every level (22.7M vs 22.6M parameters). Does the best location move from the stem to the fusion block? | 60 (+60 ISLES) |
| [`arch.txt`](experiments/arch.txt) | Architecture × normalization: DynUNet or SegResNet, instance or batch norm (true FedBN) | 100 |
| [`baselines.txt`](experiments/baselines.txt) | FedProx + fine-tuning, Ditto (λ 0.1, 1), FedRep-style alternating updates, centralized training with and without fine-tuning | 60 |

Analyses: `scripts/experiment_tests.py` (injected shift, size caps and their controls), `scripts/prefix_space.py` (PLayer-FL vs best prefix vs best overall), `scripts/controls.py` (fusion, architecture, normalization).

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
| `scripts/experiment_tests.py` | injected heterogeneity, size caps and their step/weight controls |
| `scripts/prefix_space.py` | PLayer-FL vs best prefix split vs best split overall, chosen on validation ([output](results/final/prefix_space.md)) |
| `scripts/controls.py` | early vs late fusion, DynUNet vs SegResNet, instance vs batch norm |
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
