# Multi-GPU Training and Rarity-Aware Sampling

## Overview

This folder contains the multi-GPU training code, rarity-aware sampler, evaluation scripts, Slurm job scripts, model checkpoints, training logs, and experimental results for our DDP experiments on NERSC Perlmutter.

All main experiments use a consistent training pipeline to ensure that results are directly comparable across GPU configurations and sampling methods.

## Files

| File | Description |
|---|---|
| `scripts/train_ddp.py` | Multi-GPU training using PyTorch DDP. Supports default and rarity-aware sampling, random seeds, learning-rate scaling, warmup, checkpoint saving, and per-epoch training logs. |
| `scripts/rarity_sampler.py` | Rarity-aware sampler that includes a fixed number of rare-finding images (Edema, Fibrosis, Pneumonia, Hernia) in each batch. |
| `scripts/eval_metrics.py` | Evaluates model checkpoints on the validation and test sets using AUROC, AUPRC, precision, recall, F1, and accuracy. |
| `scripts/check_sampler.py` | Checks the number of rare-finding images included in training batches. |
| `run_1gpu.sh`, `run_2gpu.sh`, `run_4gpu.sh`, `run_8gpu.sh` | Slurm job scripts for training on 1, 2, 4, and 8 GPUs. |
| `run_eval.sh` | Slurm job script for model evaluation. |
| `pretrained/` | ImageNet pretrained DenseNet-121 weights. |
| `logs/` | Slurm output, error, and GPU utilization logs. |
| `results/` | Training histories, validation AUROC, and evaluation metrics. |
| `checkpoints/` | Best saved model checkpoints. |

`dataset.py` and `model.py` come from `preprocessing/` and must be copied into `scripts/` before running.

## Final Experiment Setup

| Setting | Value |
|---|---|
| Model | DenseNet-121, ImageNet pretrained |
| Images | 224 x 224 preprocessed images (`processed_images/`) |
| Batch size | 64 per GPU |
| Global batch size | 64 / 128 / 256 / 512 on 1 / 2 / 4 / 8 GPUs |
| Base learning rate | 0.0001 at 1 GPU |
| Learning-rate scaling | Linear |
| Warmup | 1 epoch |
| Epochs | 8 |
| Checkpoint selection | Best validation AUROC |
| Rarity-aware sampling | 8 rare-finding images per batch of 64 (12.5%) |
| Data loader workers | 8 per GPU |
| Seeds | 0, 1, 2; additional seeds 3 and 4 for 8-GPU experiments |
| Optimizer | AdamW, mixed precision |
| GPUs | NVIDIA A100 80GB |

## How to Run

### 1. Set Up the Project

Copy this folder to your scratch space and add the required dataset and model files:

```bash
mkdir -p "$SCRATCH/DDL_ChestXray"
cp -r ddp_rarity_sampling/. "$SCRATCH/DDL_ChestXray/"
cp preprocessing/dataset.py preprocessing/model.py "$SCRATCH/DDL_ChestXray/scripts/"
cd "$SCRATCH/DDL_ChestXray"
mkdir -p logs results checkpoints
```

### 2. Submit a Training Job

Example: 2 GPUs, rarity-aware sampling, 8 epochs, and seed 1.

```bash
sbatch -t 01:00:00 --export=ALL,SAMPLER=rarity,EPOCHS=8,SEED=1 run_2gpu.sh
```

### 3. Training Parameters

The following settings can be passed using `--export`:

| Variable | Default | Meaning |
|---|---|---|
| `SAMPLER` | `default` | Default or rarity-aware sampling (`rarity`) |
| `EPOCHS` | 1 | Number of training epochs |
| `SEED` | 0 | Random seed |
| `BATCH` | 64 | Batch size per GPU |
| `RPB` | 8 | Rare images per batch (rarity-aware only) |
| `LRSCALE` | `linear` | Learning-rate scaling: `linear`, `sqrt`, or `none` |
| `WARMUP` | 1 | Number of warmup epochs |
| `WORKERS` | 8 | Data loader workers per GPU |
| `MAXTRAIN`, `MAXVAL` | 0 | Limit images for testing (0 = full dataset) |

### 4. Experiment-Specific Settings

#### Sampler Ratio Experiment

For the 1-GPU rarity-aware sampling experiment:

- `RPB=4`: 6.25% rare-finding images per batch.
- `RPB=8`: 12.5% rare-finding images per batch.
- `RPB=16`: 25% rare-finding images per batch.

#### Fixed Global Batch Experiment

The fixed global batch experiment maintains a global batch size of 256 across GPU configurations and disables learning-rate scaling using `LRSCALE=none`.

| GPUs | Batch per GPU | Global Batch Size | Rare Images per GPU Batch |
|---:|---:|---:|---:|
| 2 | 128 | 256 | 16 |
| 4 | 64 | 256 | 8 |
| 8 | 32 | 256 | 4 |

Rarity-aware experiments maintain a consistent rare-finding sampling ratio of 12.5%.

## 8-GPU Multi-Node Training

The 8-GPU configuration uses two NERSC Perlmutter compute nodes with four NVIDIA A100 80GB GPUs per node. PyTorch DDP synchronizes training across all eight GPUs.

Ten final 8-GPU training runs were completed:

- Five default sampling runs (seeds 0–4).
- Five rarity-aware sampling runs (seeds 0–4).

The model checkpoints and Slurm training logs are available in `checkpoints/` and `logs/`, respectively.

## Output Files

Each run is identified by its GPU count, sampling method, and random seed, such as `8gpu_rarity_seed2`.

Additional settings are included in filenames when they differ from the default configuration, such as `_bs128`, `_rpb4`, `_none`, or `_sqrt`.

| File | Contents |
|---|---|
| `logs/chestxray_<N>gpu_<jobid>.out` | Training configuration, loss, throughput, training time, GPU hours, and validation AUROC |
| `logs/chestxray_<N>gpu_<jobid>.err` | Slurm error and warning logs |
| `logs/gpu_util_<jobid>.csv` | GPU utilization and memory usage |
| `logs/gpu_util_<jobid>_<hostname>.csv` | Per-node GPU utilization and memory usage for multi-node runs |
| `results/history_<tag>.csv` | Per-epoch training history |
| `results/validation_auc_<tag>.csv` | Per-disease validation AUROC at the best epoch |
| `checkpoints/densenet121_<tag>.pt` | Best model checkpoint |

## Setup Tests

### Speed Test (1 GPU, 20,000 Images, 1 Epoch)

| Setting | Images/sec | GPU Utilization |
|---|---:|---:|
| 8 workers, batch 16 | 214 | 25% |
| 16 workers, batch 16 | 227 | 33% |
| 8 workers, batch 64 | 608 | 39% |

Increasing the batch size from 16 to 64 improved throughput by approximately 2.8x. Increasing the number of data loader workers provided only a small improvement. Therefore, the main experiments use 8 workers and a batch size of 64 per GPU.

Logs: `logs/int_w*_b*.out`.

### Epoch Test (1 GPU, 20 Epochs)

Validation AUROC peaked at epoch 4 (0.827) and decreased to approximately 0.73 by epoch 20, while training loss continued to decrease.

These results suggest overfitting during longer training runs. Therefore, the final experiments use 8 epochs and save the checkpoint with the highest validation AUROC.

Results: `results/epoch_test_history_1gpu.csv`.

### Learning Rate Scaling Test (8 GPUs)

Linear and square root learning-rate scaling were compared using the full dataset, default sampling, two epochs, seed 0, and a global batch size of 512.

| Metric | Linear Scaling | Square Root Scaling |
|---|---:|---:|
| Learning rate | 0.0008 | 0.00028284 |
| Best validation AUROC | 0.8152 | 0.8038 |
| Final training loss | 0.1346 | 0.1383 |
| Total training time (s) | 92.27 | 102.18 |
| Training GPU hours | 0.2050 | 0.2271 |

Linear scaling achieved higher validation AUROC, lower training loss, and approximately 9.7% lower training time.

Based on these preliminary results, linear scaling was selected for the main GPU scaling experiments.

The learning rate is calculated by multiplying the base learning rate (0.0001) by the number of GPUs.

| GPUs | Global Batch Size | Learning Rate |
|---:|---:|---:|
| 1 | 64 | 0.0001 |
| 2 | 128 | 0.0002 |
| 4 | 256 | 0.0004 |
| 8 | 512 | 0.0008 |

All main GPU scaling experiments use one warmup epoch. Fixed global batch experiments use `LRSCALE=none`.

Detailed results are available in `results/lr_tests/`.

## Midterm Results

Earlier 1-GPU and 2-GPU experiments used the original 1024 x 1024 images, a batch size of 16, and one training epoch.

These experiments used an earlier version of the training pipeline and are retained for reference.