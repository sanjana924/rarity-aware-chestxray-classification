# Rarity-Aware Chest X-Ray Classification
Distributed Deep Learning (Fall 2026) - Rutgers University

## Project Overview

This project investigates whether **rarity-aware sampling can improve the detection of less common diseases in chest X-ray images while maintaining efficient multi-GPU training**.

Medical image datasets often contain an uneven distribution of disease labels. Some findings appear frequently, while others have relatively few examples. This class imbalance can make it difficult for deep learning models to recognize less common diseases, even when they achieve strong overall classification performance.

To investigate this problem, we use a pretrained **DenseNet-121** model to classify 14 findings in chest X-ray images. We compare standard random sampling with rarity-aware sampling, which increases the representation of images containing selected rare findings during training.

We also study training performance across different GPU configurations to understand the relationship between sampling strategies, disease-level classification performance, and computational efficiency.

Our goal is to determine whether prioritizing rare-disease examples can improve their classification performance without substantially increasing training time or negatively affecting overall model performance.

---

## Research Question

**Can rarity-aware sampling improve rare-disease detection during multi-GPU training without significantly increasing training time?**

To answer this question, our project investigates three areas:

1. **Overall Classification Performance:** How does rarity-aware sampling affect the model's overall classification performance compared with standard sampling?
2. **Per-Disease Performance and Sampling Ratios:** Do individual rare diseases benefit from increased sampling, and how does changing the rare-image sampling quota affect classification performance?
3. **Multi-GPU Scaling and Efficiency:** How does increasing the number of GPUs affect training time, throughput, and computational efficiency?

Together, these experiments help us evaluate the tradeoffs between improving rare-disease recognition and maintaining efficient model training.

## Dataset

We use the **NIH ChestX-ray14 dataset**, a publicly available collection of chest X-ray images with labels for 14 thoracic findings.

### Dataset Overview

| Property | Description |
|---|---|
| Dataset | NIH ChestX-ray14 |
| Total images | 112,120 |
| Total patients | 30,805 |
| Classification task | Multi-label classification |
| Disease categories | 14 |
| Image input size | 224 × 224 |
| Training images | 77,988 |
| Validation images | 8,536 |
| Testing images | 25,596 |

Unlike single-label classification, multi-label classification allows an image to contain more than one disease finding. Our model therefore predicts an independent score for each of the 14 categories.

### Data Preprocessing

Before training, the dataset undergoes several preprocessing steps:

- **Data Cleaning:** Clean metadata and verify image files against the dataset records.
- **Label Encoding:** Convert the 14 disease categories into binary labels indicating the presence or absence of each finding.
- **Patient-Level Splitting:** Separate training, validation, and testing data by patient to reduce the risk of data leakage.
- **Image Preparation:** Prepare images for the DenseNet-121 input pipeline, including resizing and normalization.
- **Class Distribution Analysis:** Calculate disease frequencies to identify common and less frequently represented findings.
- **Data Organization:** Create CSV manifests linking image paths to their corresponding disease labels.

The dataset is divided into training, validation, and testing subsets so that model development and evaluation can be performed separately.

## Model Architecture

We use **DenseNet-121**, a convolutional neural network architecture that uses dense connections between layers to support feature reuse and information flow.

The model is initialized with pretrained ImageNet weights, and its final classification layer is replaced with a 14-output layer corresponding to the 14 chest X-ray findings.

Our training pipeline uses:

- **Model:** DenseNet-121 with ImageNet-pretrained weights
- **Task:** Multi-label chest X-ray classification
- **Loss Function:** Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`)
- **Optimizer:** AdamW
- **Hardware:** NVIDIA A100 80 GB GPUs on NERSC Perlmutter
- **Evaluation Metric:** Area Under the Receiver Operating Characteristic Curve (AUROC)

We use AUROC because it evaluates how well the model distinguishes positive and negative examples across different classification thresholds. We examine both overall macro-AUROC and individual disease AUROCs.

## Sampling Methods

A major focus of this project is comparing standard sampling with rarity-aware sampling.

### 1. Default Sampling

Default sampling shuffles the training data without enforcing a specific quota for rare-disease images.

As a result, the frequency of rare findings encountered during training generally reflects their frequency in the dataset.

This provides the baseline against which rarity-aware sampling is evaluated.

### 2. Rarity-Aware Sampling

Rarity-aware sampling increases the representation of images containing selected rare findings during training.

For our experiments, the sampler prioritizes images containing at least one of the following findings:

- Edema
- Fibrosis
- Pneumonia
- Hernia

Images containing one or more of these findings are eligible for the rare-image sampling pool.

By reserving a portion of each training batch for images from this pool, we investigate whether increasing exposure to rare findings helps the model learn to recognize them more effectively.

### Sampling Ratio Experiments

We evaluate several rarity-aware sampling configurations with different rare-image quotas.

| Configuration | Rare-group images targeted per batch | Purpose |
|---|---|---|
| Default | No enforced quota | Baseline comparison |
| RPB4 | 4 images | Moderate rare-image prioritization |
| RPB8 | 8 images | Increased rare-image prioritization |
| RPB16 | 16 images | More aggressive rare-image prioritization |

Here, **RPB** represents the targeted number of rare-group images per batch.

The experiments allow us to investigate whether increasing rare-image exposure improves disease-level classification performance or introduces tradeoffs in overall model accuracy.

The exact percentage represented by each quota depends on the batch size used in the experiment.

## Experimental Approach

Our project combines classification evaluation, sampling analysis, and GPU performance measurements.

### Overall Model Evaluation

We evaluate the model's overall classification performance using validation macro-AUROC.

This provides a baseline for understanding whether rarity-aware sampling improves or reduces performance across the 14 disease categories.

### Per-Disease and Sampler-Ratio Analysis

We examine individual disease AUROCs to determine whether rarity-aware sampling benefits less frequently represented findings.

Rather than relying only on overall performance, this analysis investigates how different sampling configurations affect specific disease categories.

We also compare multiple sampling quotas to identify whether moderate or aggressive rare-image prioritization produces better results.

For the completed single-GPU Phase 2 experiments, we evaluated four sampling configurations across five random seeds, resulting in 20 training runs.

Detailed experiment settings, per-disease results, and summary calculations are documented in the `phase2_1gpu_experiments/` directory.

### Multi-GPU Scaling and Efficiency

We investigate model training across different GPU configurations, including 1, 2, 4, and 8 GPUs.

This part of the project examines:

- Training time across different GPU counts
- Throughput and processing efficiency
- GPU utilization and computational cost
- Scaling behavior as additional GPUs are introduced

These measurements help us understand whether training can be accelerated efficiently while supporting our broader goal of improving rare-disease classification.

## Evaluation Metrics

We use several metrics to evaluate model performance and computational efficiency.

| Metric | Purpose |
|---|---|
| Macro-AUROC | Measures overall classification performance by averaging available disease-level AUROCs |
| Per-Disease AUROC | Measures classification performance for each individual finding |
| Training Time | Measures how long model training takes |
| Throughput | Measures the number of images processed per second |
| GPU Utilization | Helps assess how effectively GPU resources are used |
| GPU-Hours | Measures GPU training resource usage |

Together, these metrics allow us to study both classification performance and training efficiency.

## Project Goals

Through our experiments, we aim to:

1. Establish a baseline for multi-label chest X-ray classification using DenseNet-121.
2. Determine whether rarity-aware sampling improves recognition of selected rare findings.
3. Compare different rare-image sampling quotas and their effects on overall and per-disease AUROC.
4. Evaluate training performance across multiple GPU configurations.
5. Identify tradeoffs between disease-level classification performance and computational efficiency.

The project is intended as an experimental investigation. We do not assume that rarity-aware sampling will always improve performance; instead, we evaluate where it helps, where it does not, and what tradeoffs emerge.

## Repository Organization

The repository contains code, preprocessing resources, experiment configurations, and evaluation results.

The `preprocessing/` directory contains dataset and model preparation code.

The `phase2_1gpu_experiments/` directory contains our single-GPU sampling experiments, including training scripts, individual run results, a summary analysis script, and detailed documentation.

Additional experiment directories contain the corresponding work for other stages of the project.

For detailed configurations and results, refer to the README files within the relevant experiment directories.

## Limitations

This project is a research investigation rather than a clinically validated diagnostic system.

Several factors may influence the experimental results, including class imbalance, limited positive examples for rare findings, random variation between training runs, and differences in computational configurations.

Increasing the sampling frequency of rare-disease images may also repeat training examples and alter the effective training distribution, potentially affecting performance on other disease categories.

Our findings should therefore be interpreted as experimental comparisons rather than evidence of clinical diagnostic reliability.

## Summary

This project explores the relationship between **rarity-aware sampling, disease-level classification performance, and multi-GPU training efficiency**.

By comparing standard and rarity-aware sampling strategies, evaluating individual chest X-ray findings, and studying training across different GPU configurations, we aim to better understand how deep learning systems can address class imbalance while making effective use of available computing resources.
