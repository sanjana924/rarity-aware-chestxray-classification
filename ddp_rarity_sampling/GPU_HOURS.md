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

The totals include 16 confirmed project jobs. Unconfirmed interactive sessions are excluded pending verification of their purpose. Queue waiting time is excluded.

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