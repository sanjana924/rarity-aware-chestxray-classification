
# Phase 2: Single-GPU Rarity-Aware Sampling Experiments

## Objective

Evaluate whether rarity-aware sampling improves validation AUROC for rare findings in multi-label chest X-ray classification, compared with standard shuffled sampling, before scaling to multi-GPU training.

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

## GPU Accounting

- **6.3135 training GPU-hours** is the sum of `gpu_hours` across all 20 history CSVs. The training code measures synchronized training-loop time only, multiplied by world size (one GPU). This excludes validation, initialization, checkpoint writing, and other overhead.
- For the original 12 jobs (seeds 0–2), the combined Slurm elapsed time was 4 h 17 min 33 sec. Those allocations reported four A100 GPUs per job even though `torchrun --nproc_per_node=1` trained on one GPU. This corresponds to approximately 17.17 allocated GPU-hours for those 12 jobs only.
- The complete 20-job Slurm allocation total has not yet been calculated. Allocated GPU-hours are distinct from measured training GPU-hours and NERSC's account-specific charging units.
- Per-epoch time and throughput are available in `results/history_*.csv`. The `gpu_utilization/`, `gpu_accounting/`, and `logs/` directories are excluded from this repository folder by `.gitignore`.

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

Model checkpoints, processed images, raw logs, and the transfer archive are not included in this repository.

## Limitations

These results represent validation-set comparisons, not held-out test results.

Five seeds were used with one training duration (8 epochs), one model, and one dataset split. Rare-label validation counts are small, so differences may reflect sampling variance.

Repeating rare examples changes the effective training distribution and can degrade performance on other labels.

No claim of improved clinical performance or multi-GPU scaling is made from these single-GPU results.