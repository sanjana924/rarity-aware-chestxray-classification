# Rarity-Aware Sampling for Multi-GPU Chest X-ray Classification

Distributed Deep Learning, Fall 2026, Rutgers University (Prof. Zhao Zhang)

Team SPaRk: Sanjana Ashok, Pravalika Chintakindi, Roshani Patel

## Overview
Chest X-ray datasets have many examples of common findings and few of rare ones, so a model can score well overall while missing rare diseases. We train DenseNet-121 on NIH ChestX-ray14 (14 findings) with PyTorch DDP on NERSC Perlmutter and compare default sampling with rarity-aware sampling on 1, 2, 4 and 8 NVIDIA A100 GPUs.

**Research question:** Can rarity-aware sampling improve rare-disease detection during multi-GPU training without significantly increasing training time?

**Answer:** Rarity-aware sampling raised rare-group test F1 by 8% to 26% at every GPU count, with about a 1% drop in overall test AUROC and at most about 5% extra training time. 8 GPUs (2 nodes) trained 2.94x faster than 1 GPU. All 80 training runs were evaluated on the 25,596-image test set.

## Repository Structure
| Folder | Contents |
|---|---|
| `preprocessing/` | Metadata cleaning, patient-level split, label frequencies, image resizing, dataset loader, model definition, 1-GPU benchmark |
| `baseline_1gpu/` | Midterm 1-GPU baseline (original 1024 x 1024 images, batch 16, 1 epoch) |
| `1gpu_experiments/` | 1-GPU runs: default, RPB4, RPB8 and RPB16, 5 seeds each (20 runs), plus the rare-disease and sampler-ratio test analysis |
| `ddp_rarity_sampling/` | Multi-GPU training code, rarity-aware sampler, evaluation and analysis scripts, Slurm job scripts, 2/4/8-GPU runs, fixed global batch runs, setup tests, combined results and figures |

Each run folder contains its checkpoints, Slurm logs, nvidia-smi GPU utilization logs and per-epoch training histories.

## Dataset and Preprocessing
| | |
|---|---|
| Dataset | NIH ChestX-ray14 |
| Images / patients | 112,120 / 30,805 |
| Labels | 14 findings, multi-label (one binary output per finding) |
| Split (by patient, no patient overlap) | Train 77,988 (69.6%), validation 8,536 (7.6%), test 25,596 (22.8%) |
| Input size | 224 x 224, aspect ratio kept with padding |

Scripts in `preprocessing/`, run in order:
1. `01_clean_metadata.py`: validates metadata for missing values, duplicate filenames, and unexpected disease labels, then creates binary labels for all 14 findings.
2. `02_split_dataset.py`: creates the patient-level train, validation and test splits (`train.csv`, `val.csv`, `test.csv`).
3. `03_label_frequencies.py`: counts each finding to identify rare labels (`label_frequencies.csv`).
4. `04_resize_images.py`: pre-resizes all images to 224 x 224.

`dataset.py` loads the images and 14-label targets, and `model.py` builds DenseNet-121 with ImageNet weights and a 14-output classifier. `benchmark_1gpu.py` and `benchmark_1gpu.slurm` are the Phase 1 single-GPU throughput benchmark (log: `bench_61900136.out`).

The images themselves are stored on Perlmutter and are not in this repository.

## Method
**Default sampling** shuffles the training set with no quota for rare findings.

**Rarity-aware sampling** (`ddp_rarity_sampling/scripts/rarity_sampler.py`) puts a fixed number of rare-group images in every batch. The rare group is any image with Edema, Fibrosis, Pneumonia or Hernia (3,112 of 77,988 training images). RPB is the number of rare images per batch of 64:

| Setting | Rare images per batch | Rare share |
|---|---|---|
| RPB4 | 4 of 64 | 6.25% |
| RPB8 (main setting) | 8 of 64 | 12.5% |
| RPB16 | 16 of 64 | 25% |

RPB applies to each GPU's batch, so with multiple GPUs every GPU sees the same rare ratio.

## Final Experiment Setup
| Setting | Value |
|---|---|
| Model | DenseNet-121, ImageNet pretrained |
| Loss / optimizer | BCEWithLogitsLoss / AdamW, mixed precision |
| Epochs | 8, keeping the checkpoint with the best validation AUROC |
| Batch size | 64 per GPU (global 64 / 128 / 256 / 512 on 1 / 2 / 4 / 8 GPUs) |
| Learning rate | 0.0001 x number of GPUs (linear scaling), 1-epoch warmup |
| Seeds | 0, 1, 2, 3, 4 for every configuration |
| Hardware | NVIDIA A100 80GB on Perlmutter; 8 GPUs use 2 nodes with 4 GPUs each |
| Evaluation | Test set (25,596 images): AUROC, AUPRC, precision, recall and F1 per finding. F1 uses a per-finding threshold chosen on the validation set. |

## Experiments
| Experiment | Runs | Location |
|---|---|---|
| 1 GPU, default and RPB8 | 10 | `1gpu_experiments/` |
| 1 GPU, sampler ratio (RPB4 and RPB16) | 10 | `1gpu_experiments/` |
| 2 GPUs, default and RPB8 | 10 | `ddp_rarity_sampling/` |
| 4 GPUs, default and RPB8 | 10 | `ddp_rarity_sampling/` |
| 8 GPUs (2 nodes), default and RPB8 | 10 | `ddp_rarity_sampling/` |
| Fixed global batch 256, no LR scaling, 2/4/8 GPUs, default and rarity-aware | 30 | `ddp_rarity_sampling/` |
| **Total** | **80** | |

In the fixed global batch runs, the per-GPU batch is 128, 64 and 32 on 2, 4 and 8 GPUs, and RPB is 16, 8 and 4, so every run keeps 12.5% rare images.

## Setup Tests
| Test | Result | Decision |
|---|---|---|
| Speed (1 GPU, 20,000 images) | Batch 16 to 64 raised throughput from 214 to 608 images/sec; 8 to 16 workers only raised it from 214 to 227. Final runs reached 547 images/sec vs. 171 at the midterm | Pre-resized 224 x 224 images, batch 64, 8 workers |
| Epochs (1 GPU, 20 epochs) | Validation AUROC peaked at epoch 4 (0.827), then fell to about 0.73 by epoch 20 | Train 8 epochs, keep the best-validation checkpoint |
| LR scaling (8 GPUs, 2 epochs) | Validation AUROC 0.8152 (linear) vs. 0.8038 (square root) | Linear scaling for all runs |

Files: `ddp_rarity_sampling/logs/int_w*_b*.out` (speed), `ddp_rarity_sampling/results/epoch_test_history_1gpu.csv` (epochs), `ddp_rarity_sampling/results/lr_tests/` (LR scaling).

## Results
All values are means across 5 seeds on the test set. Rare metrics are averaged over Edema, Fibrosis, Pneumonia and Hernia. Training time excludes validation. Standard deviations are in `ddp_rarity_sampling/results/final_eval/final_table_all.csv`, and figures are in `ddp_rarity_sampling/results/final_eval/figures/`.

### Main experiments
| GPUs | Sampler | Training time (s) | Images/sec | Speedup | Test AUROC | Rare test AUROC | Test F1 | Rare test F1 |
|---|---|---|---|---|---|---|---|---|
| 1 | Default | 1143.40 | 546.85 | 1.00x | 0.8000 | 0.7999 | 0.3081 | 0.1440 |
| 1 | Rarity (RPB8) | 1196.62 | 521.63 | 1.00x | 0.7913 | 0.8017 | 0.3006 | 0.1561 |
| 2 | Default | 1018.11 | 614.72 | 1.12x | 0.7985 | 0.7958 | 0.3066 | 0.1435 |
| 2 | Rarity (RPB8) | 1013.26 | 618.13 | 1.18x | 0.7912 | 0.8020 | 0.3037 | 0.1642 |
| 4 | Default | 675.92 | 928.81 | 1.69x | 0.7979 | 0.7997 | 0.3051 | 0.1406 |
| 4 | Rarity (RPB8) | 645.91 | 976.42 | 1.85x | 0.7886 | 0.8003 | 0.3040 | 0.1775 |
| 8 | Default | 388.25 | 1617.59 | 2.94x | 0.7935 | 0.8001 | 0.3014 | 0.1485 |
| 8 | Rarity (RPB8) | 403.08 | 1561.96 | 2.97x | 0.7817 | 0.7846 | 0.2999 | 0.1719 |

Speedup is 1-GPU training time divided by N-GPU training time, with the same sampler.

- Rarity-aware sampling raised rare test F1 at every GPU count: +8% (1 GPU), +14% (2), +26% (4), +16% (8). The 4-GPU gain is the only one where the error bars (standard deviation across seeds) do not overlap.
- Overall test AUROC was about 1 to 1.5% lower with rarity-aware sampling.
- Scaling efficiency was 56% on 2 GPUs, 42% on 4 and 37% on 8. Every step, all GPUs must average gradients and synchronize batch norm, and on 8 GPUs this also crosses 2 nodes.

### Rare findings (change in test F1, rarity-aware minus default)
| Finding | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs |
|---|---|---|---|---|
| Edema | -0.0278 | -0.0215 | +0.0014 | -0.0051 |
| Fibrosis | +0.0132 | +0.0179 | +0.0024 | -0.0369 |
| Hernia | +0.0778 | +0.1064 | +0.1443 | +0.1445 |
| Pneumonia | -0.0151 | -0.0197 | -0.0005 | -0.0090 |

Most of the rare-group gain comes from Hernia. Files: `1gpu_experiments/analysis_results/`.

### Sampler ratio (1 GPU)
| Sampler | Test AUROC | Rare test AUROC | Rare test F1 |
|---|---|---|---|
| Default | 0.8000 | 0.7999 | 0.1440 |
| RPB4 (6.25%) | 0.7966 | 0.8016 | 0.1596 |
| RPB8 (12.5%) | 0.7913 | 0.8017 | 0.1561 |
| RPB16 (25%) | 0.7545 | 0.7741 | 0.1470 |

RPB4 had the highest rare F1 while keeping overall AUROC close to default. RPB16 lowered both overall and rare AUROC.

### Fixed global batch (256, LR 0.0001, no scaling)
| Run | Per-GPU batch | Training time (s) | Images/sec | Test AUROC | Rare test F1 |
|---|---|---|---|---|---|
| 2 GPUs, default | 128 | 699.48 | 896.34 | 0.7912 | 0.1294 |
| 2 GPUs, rarity (RPB16) | 128 | 678.49 | 928.57 | 0.7758 | 0.1273 |
| 4 GPUs, default | 64 | 695.45 | 898.92 | 0.7934 | 0.1367 |
| 4 GPUs, rarity (RPB8) | 64 | 633.51 | 991.35 | 0.7772 | 0.1296 |
| 8 GPUs, default | 32 | 566.49 | 1112.60 | 0.7926 | 0.1357 |
| 8 GPUs, rarity (RPB4) | 32 | 566.38 | 1113.37 | 0.7774 | 0.1336 |

- With the batch and learning rate fixed, default test AUROC was about the same on 2, 4 and 8 GPUs (0.791 to 0.793).
- On 4 GPUs with the same global batch of 256, linear LR scaling (0.0004, main experiment) gave higher test AUROC than 0.0001 (0.7979 vs. 0.7934).
- Without LR scaling, rarity-aware sampling did not improve rare F1 at any GPU count.

### Comparison with published results (mean test AUROC)
| Study | AUROC |
|---|---|
| Wang et al. (2017) | 0.745 |
| Yao et al. (2018) | 0.761 |
| **Ours (1 GPU, default, 5 seeds)** | **0.800** |
| Baltruschat et al. (2019) | 0.806 |
| Guendel et al. (2018) | 0.807 |

These studies used different splits and training settings, so the comparison is approximate.

## GPU Usage
| Team member | Experiments | Training GPU-hours | Allocated GPU-hours | Avg. active GPU utilization |
|---|---|---|---|---|
| Pravalika | 1 GPU: 20 runs | 6.31 | 29.20 | 60.5% |
| Sanjana | 2 and 4 GPUs: 20 runs | 12.99 | 30.30 | 62.2% (2 GPUs 57.5%, 4 GPUs 66.9%) |
| Roshani | 8 GPUs: 10 runs; fixed global batch: 30 runs | 33.18 | 52.43 | 77.5% (8 GPUs) |
| **Total** | 80 runs and setup tests | **52.48** | **111.93** | |

- **Training GPU-hours:** Training time x GPUs used, logged per epoch by `train_ddp.py` (`gpu_hours` in each history file).
- **Allocated GPU-hours:** Slurm elapsed time x GPUs allocated. The regular queue reserves a full 4-GPU node, so 1 and 2 GPU jobs are billed for 4 GPUs. Includes midterm runs, setup tests and evaluation jobs.
- **Utilization:** Single-GPU utilization was calculated from Slurm accounting records across 20 training runs, yielding a 60.7% simple average and a 60.5% time-weighted average. Multi-GPU utilization was measured using nvidia-smi samples collected every five seconds and averaged over active GPUs.

Records: `1gpu_experiments/gpu_evidence/` (1 GPU: Slurm accounting and utilization), `ddp_rarity_sampling/results/gpu_hours_runs.csv` and `gpu_util_runs.csv` (2 and 4 GPUs), `ddp_rarity_sampling/GPU_HOURS.md` (8 GPUs, LR test, fixed global batch).

## Code
| File | Purpose |
|---|---|
| `ddp_rarity_sampling/scripts/train_ddp.py` | DDP training: default or rarity-aware sampling, seeds, LR scaling (linear, sqrt or none), warmup, best-checkpoint saving, per-epoch history |
| `ddp_rarity_sampling/scripts/rarity_sampler.py` | Rarity-aware distributed sampler |
| `ddp_rarity_sampling/tests/test_rarity_sampler.py` | Unit test for sampler input validation |
| `ddp_rarity_sampling/scripts/check_sampler.py` | Counts rare images per training step for each sampler |
| `ddp_rarity_sampling/scripts/eval_metrics.py` | Test-set evaluation of checkpoints (per-finding metrics and summary) |
| `ddp_rarity_sampling/scripts/summarize_runs.py` | Combines test results and histories into mean and std per configuration |
| `ddp_rarity_sampling/scripts/plot_results.py` | Results figures |
| `ddp_rarity_sampling/scripts/gpu_hours_runs.sh`, `gpu_util_runs.py` | GPU-hours and utilization per run |
| `ddp_rarity_sampling/scripts/eval_metrics_8gpu.py`, `analyze_8gpu_results.py`, `plot_8gpu_results.py` | 8-GPU evaluation, analysis and figures |
| `1gpu_experiments/summarize_results.py`, `analyze_test_results.py` | 1-GPU validation summary and rare-finding / sampler-ratio test analysis |
| `run_1gpu.sh`, `run_2gpu.sh`, `run_4gpu.sh`, `run_8gpu.sh`, `run_eval.sh` | Slurm job scripts |

## How to Run (Perlmutter)
Paths to the data (`/pscratch/...`) and the Slurm account (`m4431_g`) are set in `preprocessing/dataset.py` and the job scripts. Change them for another environment.

```bash
cp -r ddp_rarity_sampling/. "$SCRATCH/DDL_ChestXray/"
cp preprocessing/dataset.py preprocessing/model.py "$SCRATCH/DDL_ChestXray/scripts/"
cd "$SCRATCH/DDL_ChestXray"
mkdir -p logs results checkpoints

# training (example: 4 GPUs, rarity-aware, seed 2)
sbatch -t 01:00:00 --export=ALL,SAMPLER=rarity,EPOCHS=8,SEED=2 run_4gpu.sh

# fixed global batch (example: 8 GPUs, default)
sbatch -t 01:00:00 --export=ALL,EPOCHS=8,SEED=0,BATCH=32,LRSCALE=none run_8gpu.sh

# evaluation, results table and figures
sbatch --export=ALL,PATTERN="checkpoints/*.pt",SUMMARY=results/test_summary_all.csv run_eval.sh
python scripts/summarize_runs.py --summaries results/test_summary_all.csv --history-dirs results --out results/final_table_all.csv
python scripts/plot_results.py
```

Job script options (`--export`): `SAMPLER` (default or rarity), `RPB` (rare images per batch, default 8), `EPOCHS`, `SEED`, `BATCH` (per GPU, default 64), `LRSCALE` (linear, sqrt or none), `WARMUP` (epochs, default 1), `WORKERS` (default 8). 1-GPU sampler-ratio runs use `1gpu_experiments/run_1gpu.sh` with the same options.

## Limitations
- Rare findings have few examples (86 Hernia cases in the test set), so per-finding results vary across seeds.
- The rare-group F1 gain comes mostly from Hernia and depends on learning-rate scaling.
- Scaling efficiency drops to 37% on 8 GPUs because of per-step synchronization.
- This is a research comparison on one dataset and one model, not a clinical tool.

## Team Contributions
- **Pravalika Chintakindi:** data cleaning, patient-level split, label frequencies, image pre-resizing, dataset loader and model, 1-GPU benchmark, 1-GPU and sampler-ratio experiments (20 runs), rare-finding and sampler-ratio test analysis.
- **Roshani Patel:** midterm 1-GPU baseline, sampler input validation and unit test, 8-GPU multi-node training, LR scaling test, 8-GPU experiments (10 runs) and analysis, fixed global batch experiments (30 runs), GPU-hours records.
- **Sanjana Ashok:** DDP training script and rarity-aware sampler, seeds / LR scaling / warmup / checkpointing, speed and epoch tests, 2- and 4-GPU experiments (20 runs), test-set evaluation of all 80 runs, combined results table, figures, GPU-hours and utilization analysis.

## Earlier Files
Files without a seed in their name (for example `checkpoints/densenet121_2gpu_rarity.pt`, `results/test_summary.csv`) are midterm runs that used the original 1024 x 1024 images, batch 16 and 1 epoch. They are kept for reference. `results/final_8gpu/` holds a copy of the 8-GPU histories used by the 8-GPU analysis scripts.

## References
- Wang et al. (2017). ChestX-ray8: Hospital-scale chest X-ray database and benchmarks. CVPR.
- Yao et al. (2018). Weakly supervised medical diagnosis and localization from multiple resolutions. arXiv:1803.07703.
- Guendel et al. (2018). Learning to recognize abnormalities in chest X-rays with location-aware dense networks. CIARP.
- Baltruschat et al. (2019). Comparison of deep learning approaches for multi-label chest X-ray classification. Scientific Reports.
- Huang et al. (2017). Densely connected convolutional networks. CVPR.
- Goyal et al. (2017). Accurate, large minibatch SGD: Training ImageNet in 1 hour. arXiv:1706.02677.
- Li et al. (2020). PyTorch distributed: Experiences on accelerating data parallel training. VLDB.
- Rajpurkar et al. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. arXiv:1711.05225.
- Holste et al. (2022). Long-tailed classification of thorax diseases on chest X-ray: A new benchmark study. Springer.
