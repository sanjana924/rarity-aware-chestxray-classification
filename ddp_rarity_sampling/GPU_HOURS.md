# GPU Hours Record

Contributor: Roshani Patel  
Platform: NERSC Perlmutter

| Experiment | Job ID | GPUs Used | GPUs Allocated | Training GPU Hours | Allocated GPU Hours |
|---|---|---:|---:|---:|---:|
| 1-GPU smoke test | 60579782 | 1 | 4 | 0.0012 | 0.0433 |
| 1-GPU full run | 60580474 | 1 | 4 | 0.1355 | 0.6267 |
| 8-GPU smoke test | 61978916 | 8 | 8 | 0.0166 | 0.2089 |
| Linear LR test | 61978990 | 8 | 8 | 0.2050 | 0.3378 |
| Square root LR test | 61978993 | 8 | 8 | 0.2271 | 0.3422 |
| 8-GPU default, seed 0 | 62022882 | 8 | 8 | 0.8400 | 1.1067 |
| 8-GPU rarity, seed 0 | 62023030 | 8 | 8 | 0.9365 | 1.2333 |
| 8-GPU default, seed 1 | 62071829 | 8 | 8 | 0.8106 | 1.0289 |
| 8-GPU default, seed 2 | 62071831 | 8 | 8 | 0.9091 | 1.1778 |
| 8-GPU rarity, seed 1 | 62071833 | 8 | 8 | 0.9156 | 1.2022 |
| 8-GPU rarity, seed 2 | 62071837 | 8 | 8 | 0.9334 | 1.2067 |
| 8-GPU default, seed 3 | 62133826 | 8 | 8 | 0.8553 | 1.1333 |
| 8-GPU default, seed 4 | 62133827 | 8 | 8 | 0.8989 | 1.1956 |
| 8-GPU rarity, seed 3 | 62133828 | 8 | 8 | 0.9033 | 1.1844 |
| 8-GPU rarity, seed 4 | 62133829 | 8 | 8 | 0.7899 | 1.0311 |
| Final evaluation of 10 models | 62200971 | 1 | 4 | N/A | 0.2200 |
| **Total** | | | | **9.3780** | **13.2789** |

## Calculation

Training GPU hours = Training seconds × GPUs used / 3600

Allocated GPU hours = Slurm elapsed seconds × GPUs allocated / 3600

Training GPU hours are obtained from the training logs. Allocated GPU hours are calculated using Slurm accounting records.

Allocated GPU hours include initialization, training, validation, checkpoint saving, evaluation, and other runtime overhead.

The final evaluation job evaluated all ten 8-GPU model checkpoints using one requested GPU. Slurm allocated four GPUs for 198 seconds, resulting in 0.2200 allocated GPU hours. Since no model training was performed during evaluation, this job is excluded from the training GPU hours total.

The original-experiment subtotals include 16 confirmed project jobs. Unconfirmed interactive sessions are excluded pending verification of their purpose. Queue waiting time is excluded.

## Fixed global batch experiments (December 2026)

| Experiment | Job ID | GPUs Used | GPUs Allocated | Training GPU Hours | Allocated GPU Hours |
|---|---|---:|---:|---:|---:|
| Fixed global 2-GPU default, seed 0 | 62425093 | 2 | 4 | 0.4164 | 0.9833 |
| Fixed global 2-GPU default, seed 1 | 62425097 | 2 | 4 | 0.3900 | 0.9322 |
| Fixed global 2-GPU default, seed 2 | 62425101 | 2 | 4 | 0.3469 | 0.8133 |
| Fixed global 2-GPU default, seed 3 | 62425105 | 2 | 4 | 0.3751 | 0.9256 |
| Fixed global 2-GPU default, seed 4 | 62425109 | 2 | 4 | 0.4146 | 0.9789 |
| Fixed global 2-GPU rarity, seed 0 | 62425095 | 2 | 4 | 0.3471 | 0.8156 |
| Fixed global 2-GPU rarity, seed 1 | 62425099 | 2 | 4 | 0.4193 | 0.9878 |
| Fixed global 2-GPU rarity, seed 2 | 62425103 | 2 | 4 | 0.4250 | 1.0122 |
| Fixed global 2-GPU rarity, seed 3 | 62425107 | 2 | 4 | 0.3489 | 0.8167 |
| Fixed global 2-GPU rarity, seed 4 | 62425111 | 2 | 4 | 0.3444 | 0.8078 |
| Fixed global 4-GPU default, seed 0 | 62425094 | 4 | 4 | 0.7799 | 0.9178 |
| Fixed global 4-GPU default, seed 1 | 62425098 | 4 | 4 | 0.7582 | 0.9056 |
| Fixed global 4-GPU default, seed 2 | 62425102 | 4 | 4 | 0.7910 | 0.9278 |
| Fixed global 4-GPU default, seed 3 | 62425106 | 4 | 4 | 0.7612 | 0.8989 |
| Fixed global 4-GPU default, seed 4 | 62425110 | 4 | 4 | 0.7734 | 0.8989 |
| Fixed global 4-GPU rarity, seed 0 | 62425096 | 4 | 4 | 0.6746 | 0.7944 |
| Fixed global 4-GPU rarity, seed 1 | 62425100 | 4 | 4 | 0.7682 | 0.8933 |
| Fixed global 4-GPU rarity, seed 2 | 62425104 | 4 | 4 | 0.7432 | 0.8756 |
| Fixed global 4-GPU rarity, seed 3 | 62425108 | 4 | 4 | 0.6354 | 0.7622 |
| Fixed global 4-GPU rarity, seed 4 | 62425112 | 4 | 4 | 0.6981 | 0.8311 |
| Fixed global 8-GPU default, seed 0 | 62271480 | 8 | 8 | 1.2442 | 1.4711 |
| Fixed global 8-GPU default, seed 1 | 62301855 | 8 | 8 | 1.0657 | 1.2844 |
| Fixed global 8-GPU default, seed 2 | 62301857 | 8 | 8 | 1.3820 | 1.7533 |
| Fixed global 8-GPU default, seed 3 | 62301861 | 8 | 8 | 1.3728 | 1.7289 |
| Fixed global 8-GPU default, seed 4 | 62301863 | 8 | 8 | 1.2296 | 1.4511 |
| Fixed global 8-GPU rarity, seed 0 | 62271486 | 8 | 8 | 1.3582 | 1.6267 |
| Fixed global 8-GPU rarity, seed 1 | 62301856 | 8 | 8 | 1.3109 | 1.5711 |
| Fixed global 8-GPU rarity, seed 2 | 62301858 | 8 | 8 | 1.1873 | 1.4689 |
| Fixed global 8-GPU rarity, seed 3 | 62301862 | 8 | 8 | 1.3632 | 1.6533 |
| Fixed global 8-GPU rarity, seed 4 | 62425184 | 8 | 8 | 1.0735 | 1.2956 |

Fixed-global successful-run training subtotal: **23.7983 GPU-hours**. Combined recorded training subtotal: **33.1763 GPU-hours** (excludes failed attempts and unrecorded sessions). The original allocated subtotal is 13.2789 GPU-hours. The fixed-global 2/4-GPU subtotal is 17.7789 GPU-hours; the fixed-global 8-GPU subtotal (including timeout) is 21.3711 GPU-hours. **Combined allocated GPU-hours: 52.4289 (47 known jobs).** Iris shows approximately 28 node-hours charged, 22 remaining, and 43.6% remaining of 50 node-hours; this is not active GPU utilization. Actual active GPU utilization requires GPU monitoring samples.

Fixed global batch: 256; LR 0.0001, no scaling; 8 epochs, one warmup epoch; five seeds per sampler; per-GPU batch/rare quota: 2 GPUs 128/16, 4 GPUs 64/8, 8 GPUs 32/4. All 30 successful histories are present. Fixed-global held-out test results are available only for 8-GPU seed 0 in the supplied archive.

## Additional Slurm accounting records

The following accounting records are already included in the totals above; do not count them again. Job-to-seed mappings were verified against the training log headers.

| Job ID | State | Elapsed seconds | GPUs allocated | Allocated GPU-hours |
|---|---|---:|---:|---:|
| 62301855 | COMPLETED | 578 | 8 | 1.2844 |
| 62301856 | COMPLETED | 707 | 8 | 1.5711 |
| 62301857 | COMPLETED | 789 | 8 | 1.7533 |
| 62301858 | COMPLETED | 661 | 8 | 1.4689 |
| 62301861 | COMPLETED | 778 | 8 | 1.7289 |
| 62301862 | COMPLETED | 744 | 8 | 1.6533 |
| 62301863 | COMPLETED | 653 | 8 | 1.4511 |
| 62301864 | TIMEOUT | 2730 | 8 | 6.0667 |

The timed-out attempt is included in allocated hours but excluded from the successful training subtotal. Job 62301864 is the rarity seed 4 attempt; job 62425184 is its successful replacement. Totals exclude any unidentified jobs outside the supplied accounting records.

## Final 8-GPU Training Configuration

- Model: DenseNet-121
- GPUs: 8
- Batch size per GPU: 64
- Global batch size: 512
- Learning rate: 0.0008
- Learning rate scaling: Linear
- Warmup: 1 epoch
- Training epochs: 8
- Data loader workers per GPU: 8
- Sampling methods: Default and rarity-aware
- Rare images per batch for rarity-aware sampling: 8
- Random seeds: 0, 1, 2, 3, and 4

## Experiment Completion

All ten final 8-GPU training runs and their test evaluations have been completed successfully. The evaluation results include per-disease metrics and a combined test summary for both sampling methods across five random seeds.
