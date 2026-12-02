
# Single-GPU Rarity-Aware Sampling Experiments

## Objective

Evaluate whether rarity-aware sampling improves classification performance for rare findings in multi-label chest X-ray classification compared with standard shuffled sampling. The single-GPU experiments compare different rare-image sampling quotas across five random seeds, using validation AUROC for checkpoint selection and held-out test-set metrics for final evaluation. These experiments also provide a baseline for the broader multi-GPU scaling study.

## Dataset and Model

- **Dataset:** NIH ChestX-ray14, containing 14 multi-label findings. The project uses predefined training and validation manifests under `manifests/` and preprocessed images under `processed_images/`.
- **Model:** DenseNet-121 initialized from local ImageNet weights (`pretrained/densenet121-a639ec97.pth`), with its classifier replaced by a 14-output linear layer.
- **Inputs:** Images are converted to three-channel grayscale tensors and normalized using ImageNet mean and standard deviation (see `../preprocessing/dataset.py`).
- **Loss and optimization:** `BCEWithLogitsLoss`, AdamW, base learning rate `1e-4`, linear learning-rate scaling (effective LR `1e-4` for one GPU), one warmup epoch, and automatic mixed precision.
- **Hardware:** One NVIDIA A100 80 GB GPU on NERSC Perlmutter, using `torchrun` with one process, batch size 64, and 8 data-loader workers.

## Experimental Design

Twenty full-data runs were completed using four sampling configurations and five random seeds (0, 1, 2, 3, and 4). Each run trained for 8 epochs, with `MAXTRAIN=0` and `MAXVAL=0` (no subset limits).

| Sampling method | Configuration | Rare-group images targeted per batch |
|---|---|---|
| Default | `SAMPLER=default` | No enforced quota |
| Rarity-aware RPB4 | `SAMPLER=rarity,RPB=4` | 4 of 64 |
| Rarity-aware RPB8 | `SAMPLER=rarity,RPB=8` | 8 of 64 |
| Rarity-aware RPB16 | `SAMPLER=rarity,RPB=16` | 16 of 64 |

The rarity-aware sampler defines **Edema, Fibrosis, Pneumonia, and Hernia** as its rare group. An image is eligible for the rare pool if it has at least one of these labels; other images form the common pool.

The sampler shuffles the pools each epoch and resizes or repeats sampled indices as needed. Oversampling can therefore repeat examples, and the last partial batch may not meet the exact quota.

Emphysema is not included in the sampler's designated rare group, even though it is among the less frequent labels in the dataset.

## Results

Results are computed across five seeds using the best validation macro-AUROC from each run. Macro-AUROC is the mean of available per-disease AUROCs.

The best checkpoint and per-disease CSV correspond to the epoch with the highest validation macro-AUROC, which is not necessarily epoch 8.

Standard deviations are sample standard deviations across five seeds.

### Overall Validation Performance

| Sampling method | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean best AUROC | Std. dev. | Training GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | 0.8266 | 0.8328 | 0.8323 | 0.8318 | 0.8302 | **0.8307** | 0.0025 | 1.5881 |
| RPB4 | 0.8254 | 0.8262 | 0.8264 | 0.8308 | 0.8267 | 0.8271 | 0.0021 | 1.5664 |
| RPB8 | 0.8198 | 0.8164 | 0.8216 | 0.8191 | 0.8151 | 0.8184 | 0.0026 | 1.6620 |
| RPB16 | 0.7909 | 0.7886 | 0.7925 | 0.7937 | 0.7875 | 0.7906 | 0.0026 | 1.4970 |

**Main finding:** Default sampling achieved the highest overall validation macro-AUROC (0.8307). RPB4 was relatively close (0.0036 lower), while more aggressive rare-image quotas reduced overall performance, especially RPB16.

These results do not demonstrate a consistent overall benefit from rarity-aware sampling.

### Rare-Disease Validation AUROC

Mean per-disease validation AUROC across five seeds, evaluated at each run's best macro-AUROC checkpoint:

| Disease | Default | RPB4 | RPB8 | RPB16 |
|---|---:|---:|---:|---:|
| Hernia | 0.8741 | **0.8822** | 0.8800 | 0.8640 |
| Pneumonia | **0.7352** | 0.7307 | 0.7161 | 0.7001 |
| Fibrosis | **0.8137** | 0.8117 | 0.7879 | 0.7629 |
| Edema | 0.9172 | **0.9197** | 0.9134 | 0.8900 |
| Emphysema (not sampler-targeted) | **0.8795** | 0.8748 | 0.8648 | 0.8109 |

RPB4 improved the mean validation AUROC for two sampler-targeted rare findings compared with Default:

- **Hernia:** 0.8741 to 0.8822 (+0.0081).
- **Edema:** 0.9172 to 0.9197 (+0.0025).

However, RPB4 slightly reduced performance for Pneumonia and Fibrosis. RPB8 also improved Hernia relative to Default, but performed worse on the other findings shown.

These improvements were not consistent across diseases. Some rare findings, particularly Hernia, have relatively few positive validation examples. Small differences should not be interpreted as statistically established improvements.

### Final Held-Out Test-Set Results

The final evaluation uses the held-out NIH ChestX-ray14 test set. Results are reported as the mean across five random seeds (0–4), using the best validation macro-AUROC checkpoint from each run. The complete per-run and aggregated evaluation files are available under `../ddp_rarity_sampling/results/final_eval/`.

#### Single-GPU Sampler-Ratio Comparison

| Sampling method | Overall test AUROC | Rare-group test AUROC | Rare-group test F1 |
|---|---:|---:|---:|
| Default | **0.8000** | 0.7999 | 0.1440 |
| RPB4 | 0.7966 | 0.8016 | **0.1596** |
| RPB8 | 0.7913 | **0.8017** | 0.1561 |
| RPB16 | 0.7545 | 0.7741 | 0.1470 |

RPB4 achieved the highest mean rare-group F1 (0.1596), compared with 0.1440 for default sampling, while maintaining relatively similar overall AUROC (0.7966 versus 0.8000). RPB8 achieved a nearly identical rare-group AUROC to RPB4, but slightly lower rare-group F1. RPB16 reduced overall AUROC substantially, suggesting that aggressive oversampling can negatively affect general classification performance.

These results indicate that moderate rarity-aware sampling can improve rare-group F1, but increasing the rare-image quota does not consistently improve performance.

#### Rare-Disease F1 Across GPU Counts

To determine whether rarity-aware improvements extend beyond Hernia, the four sampler-targeted findings—Edema, Fibrosis, Pneumonia, and Hernia—were evaluated individually across the main 1-, 2-, 4-, and 8-GPU configurations.

The table below reports the change in mean test F1 between rarity-aware and default sampling, averaged across five seeds for each configuration. Positive values indicate an improvement from rarity-aware sampling.

| Disease | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs |
|---|---:|---:|---:|---:|
| Edema | −0.0278 | −0.0215 | +0.0014 | −0.0051 |
| Fibrosis | +0.0132 | +0.0179 | +0.0024 | −0.0369 |
| Hernia | **+0.0778** | **+0.1064** | **+0.1443** | **+0.1445** |
| Pneumonia | −0.0151 | −0.0197 | −0.0005 | −0.0090 |

Hernia showed the most consistent improvement, with higher mean F1 under rarity-aware sampling at every GPU count. Fibrosis showed smaller improvements at 1, 2, and 4 GPUs but decreased at 8 GPUs. Edema and Pneumonia generally showed little improvement or slight decreases.

Therefore, the benefit of rarity-aware sampling is disease-dependent rather than uniform across all four rare findings. The rare-group average can obscure differences between individual diseases, particularly when one disease contributes a substantial improvement.

The complete mean and sample standard deviation values for each disease and configuration are available in `analysis_results/rare_disease_summary.csv`. The direct comparisons are recorded in `analysis_results/rare_disease_comparison.csv`, and the sampler-ratio results are available in `analysis_results/sampler_ratio_summary.csv`.

All reported differences are descriptive comparisons across five seeds and should not be interpreted as statistically significant without additional testing.

## GPU Accounting

- **6.3135 training GPU-hours** is the sum of `gpu_hours` across all 20 history CSVs. The training code measures synchronized training-loop time only, multiplied by world size (one GPU). This excludes validation, initialization, checkpoint writing, and other overhead.
- For the original 12 jobs (seeds 0–2), the combined Slurm elapsed time was 4 h 17 min 33 sec. Those allocations reported four A100 GPUs per job even though `torchrun --nproc_per_node=1` trained on one GPU. This corresponds to approximately 17.17 allocated GPU-hours for those 12 jobs only.
- The complete 20-job Slurm allocation total has not yet been calculated. Allocated GPU-hours are distinct from measured training GPU-hours and NERSC's account-specific charging units.
- Per-epoch time and throughput are available in `results/history_*.csv`. Training logs and checkpoints are included under `phase2_training/`. GPU utilization and accounting files are maintained separately and may be excluded from version control.

## Reproducing the Runs on Perlmutter

The repository's `../preprocessing/dataset.py` and `../preprocessing/model.py` provide the data loader and DenseNet-121 model.

The runtime project root must contain:

```text
chestxray_project/
├── manifests/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── processed_images/
├── pretrained/
│   └── densenet121-a639ec97.pth
├── preprocessing/
│   ├── dataset.py
│   └── model.py
└── phase2_1gpu_experiments/
    ├── run_1gpu.sh
    ├── scripts/
    │   ├── train_ddp.py
    │   ├── rarity_sampler.py
    │   ├── check_sampler.py
    │   └── eval_metrics.py
    └── results/
```

The code currently uses an absolute Perlmutter project path in `../preprocessing/dataset.py`, and `run_1gpu.sh` also hardcodes the project directory and Slurm account (`m4431_g`). Adjust these for another environment.

`train_ddp.py` imports `dataset` and `model` directly. Ensure the preprocessing directory is available on `PYTHONPATH` or is otherwise importable.

Install or use the required PyTorch, torchvision, NumPy, pandas, Pillow, and scikit-learn packages. On Perlmutter, the job script loads the PyTorch module.

Ensure the Slurm `logs/` and `gpu_utilization/` directories exist before submission.

### Running a Default Experiment

From `phase2_1gpu_experiments/`, submit a full default run using:

```bash
sbatch --export=ALL,SAMPLER=default,EPOCHS=8,SEED=0,MAXTRAIN=0,MAXVAL=0,BATCH=64,WORKERS=8,WARMUP=1 run_1gpu.sh
```

### Running a Rarity-Aware Experiment

For rarity-aware runs, set `SAMPLER=rarity` and `RPB=4`, `8`, or `16`.

For example:

```bash
sbatch --export=ALL,SAMPLER=rarity,RPB=4,EPOCHS=8,SEED=0,MAXTRAIN=0,MAXVAL=0,BATCH=64,WORKERS=8,WARMUP=1 run_1gpu.sh
```

Repeat each configuration using `SEED=0`, `1`, `2`, `3`, and `4` for a total of 20 jobs.

The launch script uses `torchrun --standalone --nproc_per_node=1` and logs GPU utilization with `nvidia-smi`.

Run jobs sequentially or manage dependencies as needed. The original Slurm resource request reserves more GPUs than the one used for training; adjust the allocation to your site's policy when reproducing.

## Files and Interpretation Notes

- `results/history_1gpu_*.csv`: Epoch-level loss, training seconds, images/sec, training GPU-hours, and validation macro-AUROC.
- `results/validation_auc_1gpu_*.csv`: Per-disease validation AUROC from each run's best macro-AUROC checkpoint.
- `scripts/`: Verified copies of the scripts used on Perlmutter.
- `summarize_results.py`: Aggregates best macro-AUROC, sample standard deviation, training GPU-hours, and mean per-disease validation AUROC across five seeds. Run using:

```bash
python phase2_1gpu_experiments/summarize_results.py
```

Model checkpoints and Slurm training logs are included under `phase2_training/checkpoints/` and `phase2_training/logs/`, respectively. The final held-out test-set evaluation results are stored in `../ddp_rarity_sampling/results/final_eval/`. The analysis script `analyze_test_results.py` produces the rare-disease and sampler-ratio comparison CSVs under `analysis_results/`. Raw and preprocessed image datasets and the transfer archive are not included in the repository.

## Limitations

## Limitations

The experiments use a single dataset, DenseNet-121 architecture, predefined data split, and eight training epochs per run. Each configuration was evaluated across five random seeds.

Although final performance was measured on a held-out test set, the number of positive examples for some rare diseases is limited. Differences between sampling methods may reflect seed variability, and no statistical significance testing was performed.

Rarity-aware sampling can repeat rare examples and change the effective training distribution, potentially improving performance for certain findings while reducing performance for others.

The strongest and most consistent rare-disease F1 improvements were observed for Hernia. Results should not be interpreted as evidence that rarity-aware sampling improves every rare disease or establishes clinical effectiveness.

The single-GPU sampler-ratio experiments isolate the effect of rare-image sampling quotas. Broader multi-GPU scaling and throughput conclusions are documented separately in `../ddp_rarity_sampling/`.
