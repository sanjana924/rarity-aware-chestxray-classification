# Multi-GPU Training and Rarity-Aware Sampling

## Overview
This folder contains the multi-GPU training code, rarity-aware sampler, evaluation scripts, Slurm job scripts, model checkpoints, training logs and experimental results for our DDP experiments on NERSC Perlmutter.

All main experiments use the same training pipeline, so results are directly comparable across GPU configurations and sampling methods.

## Files
| File | Description |
|---|---|
| `scripts/train_ddp.py` | Multi-GPU training with PyTorch DDP. Supports default and rarity-aware sampling, random seeds, learning-rate scaling, warmup, best-checkpoint saving and per-epoch training logs. |
| `scripts/rarity_sampler.py` | Rarity-aware sampler that includes a fixed number of rare-finding images (Edema, Fibrosis, Pneumonia, Hernia) in each batch, split across GPUs. |
| `scripts/eval_metrics.py` | Evaluates model checkpoints on the validation and test sets (AUROC, AUPRC, precision, recall, F1, accuracy). |
| `scripts/eval_metrics_8gpu.py` | Same evaluation as `eval_metrics.py`, limited to the 10 main 8-GPU checkpoints. Writes to `results/final_8gpu_eval/`. |
| `scripts/analyze_8gpu_results.py` | Compares the 8-GPU default and rarity-aware runs across seeds (overall, rare-disease and per-disease metrics). Writes to `results/final_8gpu_analysis/`. |
| `scripts/plot_8gpu_results.py` | Creates figures from the 8-GPU analysis in `results/final_8gpu_analysis/figures/`. |
| `scripts/check_sampler.py` | Checks how many rare-finding images appear per training step with each sampler. |
| `run_1gpu.sh`, `run_2gpu.sh`, `run_4gpu.sh` | Slurm job scripts for 1, 2 and 4 GPUs (single node). |
| `run_8gpu.sh` | Slurm job script for 8 GPUs (two nodes, four GPUs each). |
| `run_eval.sh`, `run_eval_8gpu.sh` | Slurm job scripts for evaluation. |
| `GPU_HOURS.md` | Per-job GPU-hour record (training and allocated) for the 8-GPU and learning-rate test runs. |
| `pretrained/` | ImageNet pretrained DenseNet-121 weights. |
| `logs/` | Slurm output, error and GPU utilization logs. |
| `results/` | Training histories, validation AUROC and evaluation metrics. |
| `checkpoints/` | Best saved checkpoint for each run. |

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
| Seeds | 0, 1, 2, 3, 4 for every main configuration |
| Optimizer | AdamW, mixed precision |
| GPUs | NVIDIA A100 80GB |

## Completed Experiments
| Experiment | Runs | Location |
|---|---|---|
| 1 GPU, default and rarity-aware, 5 seeds | 10 | `1gpu_experiments/` |
| 1 GPU, sampler ratio (RPB=4 and RPB=16), 5 seeds | 10 | `1gpu_experiments/` |
| 2 GPUs, default and rarity-aware, 5 seeds | 10 | this folder |
| 4 GPUs, default and rarity-aware, 5 seeds | 10 | this folder |
| 8 GPUs, default and rarity-aware, 5 seeds | 10 | this folder (`results/final_8gpu/`) |
| Fixed global batch, 8 GPUs, default and rarity-aware, 5 seeds | 10 | this folder (checkpoints and logs) |
| Fixed global batch, 2 and 4 GPUs | in progress | |

## How to Run
### 1. Set up the project
Copy this folder to your scratch space and add the dataset and model files:
```bash
mkdir -p "$SCRATCH/DDL_ChestXray"
cp -r ddp_rarity_sampling/. "$SCRATCH/DDL_ChestXray/"
cp preprocessing/dataset.py preprocessing/model.py "$SCRATCH/DDL_ChestXray/scripts/"
cd "$SCRATCH/DDL_ChestXray"
mkdir -p logs results checkpoints
```

### 2. Submit a training job
Example: 2 GPUs, rarity-aware sampling, 8 epochs, seed 1.
```bash
sbatch -t 01:00:00 --export=ALL,SAMPLER=rarity,EPOCHS=8,SEED=1 run_2gpu.sh
```

### 3. Training parameters
Settings are passed with `--export`:

| Variable | Default | Meaning |
|---|---|---|
| `SAMPLER` | `default` | `default` or `rarity` |
| `EPOCHS` | 1 | Number of training epochs (8 for final runs) |
| `SEED` | 0 | Random seed (0 to 4) |
| `BATCH` | 64 | Batch size per GPU |
| `RPB` | 8 | Rare images per batch (rarity-aware only) |
| `LRSCALE` | `linear` | Learning-rate scaling: `linear`, `sqrt` or `none` |
| `WARMUP` | 1 | Warmup length in epochs |
| `WORKERS` | 8 | Data loader workers per GPU |
| `MAXTRAIN`, `MAXVAL` | 0 | Limit images for quick tests (0 = full dataset) |

### 4. Experiment-specific settings
**Sampler ratio experiment** (1 GPU, rarity-aware):
- `RPB=4`: 6.25% rare-finding images per batch
- `RPB=8`: 12.5% rare-finding images per batch (main setting)
- `RPB=16`: 25% rare-finding images per batch

**Fixed global batch experiment:** keeps the global batch at 256 on every GPU count and disables learning-rate scaling (`LRSCALE=none`).

| GPUs | Batch per GPU | Global batch | Rare images per GPU batch |
|---|---|---|---|
| 2 | 128 | 256 | 16 |
| 4 | 64 | 256 | 8 |
| 8 | 32 | 256 | 4 |

Rarity-aware runs keep the rare-finding ratio at 12.5%.

## 8-GPU Multi-Node Training
The 8-GPU configuration uses two Perlmutter compute nodes with four NVIDIA A100 80GB GPUs per node. PyTorch DDP synchronizes training across all eight GPUs. The master address and port are set automatically from the Slurm node list and job ID, and GPU utilization is recorded separately for each node.

## Output Files
Each run is identified by its GPU count, sampling method and random seed, for example `4gpu_rarity_seed2`. Extra settings are added to the name when they differ from the defaults (`_bs128`, `_rpb4`, `_none`, `_sqrt`).

| File | Contents |
|---|---|
| `logs/chestxray_<N>gpu_<jobid>.out` | Training configuration, loss, throughput, training time, GPU-hours and validation AUROC |
| `logs/chestxray_<N>gpu_<jobid>.err` | Slurm error and warning logs |
| `logs/gpu_util_<jobid>.csv` | GPU utilization and memory usage every 5 seconds |
| `logs/gpu_util_<jobid>_<hostname>.csv` | Per-node GPU utilization for 8-GPU runs |
| `results/history_<tag>.csv` | One row per epoch |
| `results/validation_auc_<tag>.csv` | Per-disease validation AUROC at the best epoch |
| `checkpoints/densenet121_<tag>.pt` | Best model checkpoint |

Subfolders:
- `results/final_8gpu/`: 8-GPU training histories and validation AUROC
- `results/final_8gpu_eval/`: 8-GPU test-set metrics
- `results/final_8gpu_analysis/`: 8-GPU comparison tables and figures
- `results/lr_tests/` and `logs/lr_tests/`: learning-rate scaling test
- `logs/final_8gpu/`: 8-GPU evaluation logs

## Setup Tests
### Speed test (1 GPU, 20,000 images, 1 epoch)
| Setting | Images/sec | GPU utilization |
|---|---|---|
| 8 workers, batch 16 | 214 | 25% |
| 16 workers, batch 16 | 227 | 33% |
| 8 workers, batch 64 | 608 | 39% |

Increasing the batch size from 16 to 64 improved throughput by about 2.8x, while more data loader workers gave only a small improvement. The main bottleneck was per-step overhead from the small batch, not image loading. The main experiments use 8 workers and a batch size of 64 per GPU. Logs: `logs/int_w*_b*.out`.

### Epoch test (1 GPU, full data, 20 epochs, default sampling)
Validation AUROC peaked at epoch 4 (0.827) and fell to about 0.73 by epoch 20, while training loss kept decreasing. This shows overfitting with longer training, so the final runs use 8 epochs and keep the checkpoint with the best validation AUROC. Results: `results/epoch_test_history_1gpu.csv`.

### Learning-rate scaling test (8 GPUs, 2 epochs)
Linear and square-root learning-rate scaling were compared with the full dataset, default sampling, seed 0 and a global batch size of 512.

| Metric | Linear scaling | Square-root scaling |
|---|---|---|
| Learning rate | 0.0008 | 0.00028284 |
| Best validation AUROC | 0.8152 | 0.8038 |
| Final training loss | 0.1346 | 0.1383 |
| Total training time (s) | 92.27 | 102.18 |
| Training GPU-hours | 0.2050 | 0.2271 |

Linear scaling gave higher validation AUROC, lower training loss and about 9.7% less training time, so it was used for all main experiments. The learning rate is the base learning rate (0.0001) times the number of GPUs:

| GPUs | Global batch | Learning rate |
|---|---|---|
| 1 | 64 | 0.0001 |
| 2 | 128 | 0.0002 |
| 4 | 256 | 0.0004 |
| 8 | 512 | 0.0008 |

Results: `results/lr_tests/`.

## Midterm Results
Earlier 1-GPU and 2-GPU runs used the original 1024 x 1024 images, a batch size of 16 and one training epoch. They used an earlier version of the training pipeline and are kept for reference (files without a seed in the name).
