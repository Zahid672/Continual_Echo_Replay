# Does structure-aware sample selection matter for replay? A controlled study of continual echocardiographic segmentation

Code, data splits and analysis scripts for the paper above (revised version of manuscript EAAI-26-27622, *Engineering Applications of Artificial Intelligence*).

A segmentation network is trained on echocardiography datasets one after another. A small replay buffer keeps frames from earlier datasets. The study compares how those frames are chosen, under one fixed protocol:

- **14 strategies.** Fine-tuning; EWC, LwF and pooled-output distillation (POD), each tuned on validation data; joint training; and nine replay variants. The replay variants are patient-stratified random, random + weighted sampler, herding, k-center, highest loss, class presence, lowest boundary density, boundary-balanced replay (BBR) and BBR + weighted sampler.
- **Three public datasets in one label space.** CAMUS (LV, myocardium, LA), CardiacNet-ASD (LV, LA) and EchoNet-Dynamic (LV), with a partial-label (marginal) loss for structures a dataset does not annotate.
- **Protocol.** Patient-level train/validation/test splits; test sets are never used for model selection. Five seeds; paired per-patient bootstrap confidence intervals and Wilcoxon tests.
- **Metrics.** Dice, HD95, ASSD, surface Dice, anatomical plausibility and a derived ejection fraction.

**Main finding.** Any replay nearly removes forgetting. No structure-aware selection rule beats patient-stratified random selection. The quality of the stored replay masks matters more than how they are ranked.

<p align="center"><img src="figures/pipeline.png" width="90%"></p>
<p align="center"><img src="figures/bbr_mechanism.png" width="90%"></p>

## Repository contents

| Path | Purpose |
|---|---|
| `continual_cardiac_seg.py` | Everything: data preparation, label harmonisation, training of all methods, evaluation, statistics, self-test |
| `make_latex_tables.py` | Builds the LaTeX tables of the paper from `cl_runs/` |
| `make_figures.py` | Qualitative figures (test frames at the 10th/50th/90th percentile of random-replay Dice) |
| `export_fig2_panels.py` | Exports image, reference, prediction and boundary panels for any frame |
| `analysis/` | Revision analyses: buffer composition, score statistics, ASD-stratified results, clinical indices, per-seed table |
| `scripts/*.bat` | Windows batch files that ran every experiment in the paper |
| `splits/` | Patient lists of every split, CardiacNet exclusions and the label codebook |

## Installation

```bash
git clone https://github.com/Zahid672/Continual_Echo_Replay.git
cd Continual_Echo_Replay
pip install -r requirements.txt   # install the CUDA build of PyTorch for GPU training
python continual_cardiac_seg.py selftest   # synthetic end-to-end run on CPU, no data needed
```

## Data

The datasets are not redistributed. Obtain them from their providers under their terms of use and place them as follows:

```
<root>/
  database_nifti/            CAMUS (NIfTI release), one folder per patient
  database_split/            CAMUS official split files (subgroup_training/validation/testing.txt)
  CardiacNet/CardiacNet-ASD/ ASD/ and Non-ASD/ folders with *_image.nii.gz and *_label.nii.gz
  EchoNet-Dynamic/           FileList.csv, VolumeTracings.csv, Videos/
```

Label harmonisation (`splits/label_codebook.json`):

| Dataset | Raw label | Structure | Shared class |
|---|---|---|---|
| CAMUS | 1 / 2 / 3 | LV cavity / myocardium / LA | 1 / 2 / 3 |
| CardiacNet | 1 / 2 | RV / RA | not used (background, marginalised) |
| CardiacNet | 3 / 4 | LA / LV | 3 / 1 |
| EchoNet-Dynamic | tracing | LV endocardium | 1 |

The CardiacNet label meanings were confirmed by the dataset authors. CardiacNet images are stored apex-down and are flipped vertically.

## Reproducing the paper

```bash
# 1. read, harmonise, split and cache all datasets, then inspect the label overlays
python continual_cardiac_seg.py prepare --root <root> --cache cl_cache
python continual_cardiac_seg.py check --cache cl_cache --out cl_check
python continual_cardiac_seg.py stats --cache cl_cache --out cl_check

# 2. one task order, several methods, five seeds
python continual_cardiac_seg.py run --cache cl_cache --out cl_runs --order camus,cardiacnet \
       --methods finetune,replay_random,bbr,joint --seeds 0,1,2,3,4 --val-every 100 --save-model

# 3. tables over seeds and paired comparisons against BBR
python continual_cardiac_seg.py analyze --results cl_runs/camus-cardiacnet --reference bbr
```

The complete grid is in `scripts/run_all.bat`, `scripts/run_final_experiments.bat` and `scripts/finish_experiments.bat`. Run them from any folder; they change to the repository root. Finished runs are skipped. Then:

```bash
python make_latex_tables.py          # all result tables
python make_figures.py               # qualitative figures
python analysis/buffer_and_score_stats.py
python analysis/dataset_correlations.py
python analysis/asd_stratified.py
python analysis/clinical_indices.py  # needs final_model.pt (run with --save-model)
python analysis/clinical_table.py
python analysis/make_revision_tables.py
python analysis/per_seed_table.py
```

`python continual_cardiac_seg.py <command> -h` lists all options. Useful options include `--memory`, `--alpha/--beta/--tau`, `--class-score {presence,pixel}`, `--lambda-ewc/--lambda-lwf/--lambda-pod`, `--corrupt-level/--corrupt-kind/--corrupt-priority/--corrupt-target` and `--patient-cap`.

## Main results (test sets, 5 seeds)

| Method | CAMUS→CardiacNet forgetting | ACC | CardiacNet→CAMUS forgetting | ACC |
|---|---|---|---|---|
| Fine-tuning | 0.299 | 0.755 | 0.152 | 0.825 |
| EWC (tuned) | 0.123 | 0.828 | 0.107 | 0.835 |
| LwF (tuned) | 0.031 | 0.833 | 0.097 | 0.836 |
| POD (tuned) | 0.079 | 0.857 | 0.087 | 0.850 |
| Random replay (patient-stratified) | 0.022 | 0.889 | 0.019 | 0.881 |
| BBR | 0.026 | 0.884 | 0.020 | 0.879 |
| BBR + weighted sampler | 0.019 | 0.888 | 0.014 | 0.884 |
| Joint training | – | 0.879 | – | 0.885 |

Forgetting is the drop in Dice on the first task, and ACC is the mean final Dice over both tasks. Buffer: 800 frames. The paper has all variants, boundary and topology metrics, three-task sequences, buffer sizes, ablations and the replay-mask perturbation study.

## Citation

The citation will be added after publication.

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep their own licences and terms of use.
