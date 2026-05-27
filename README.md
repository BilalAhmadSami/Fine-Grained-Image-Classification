# Fine-Grained Knife Classification with Deep Learning

**Systematic hyperparameter tuning and architecture benchmarking for fine-grained image classification — evaluated on a 543-class knife dataset.**

This project was completed as part of an MSc Artificial Intelligence programme at the University of Surrey (Module: Fundamentals of Machine Learning).

> **Note:** The training codebase was provided by the University of Surrey and is subject to copyright — it is not included in this repository. This repository documents the experimental methodology, hyperparameter configurations, and results.

---

## Task Overview

The goal was to classify knife images into 543 fine-grained categories using deep neural networks trained with PyTorch. The assignment was structured as a sequential hyperparameter tuning exercise across three sections.

**Dataset:** ~25,250 training images across 543 knife classes, with a validation set of 440 images and a test set of 469 images. Performance is measured using mean Average Precision (mAP) on the test set.

---

## Section 1 — Architecture Comparison

Three model architectures were trained with identical default hyperparameters (Adam optimiser, lr=5e-5, CosineAnnealingLR, 10 epochs, batch size=32) and evaluated on the test set.

| Model | Test mAP | Test F1 | Eval Time |
|---|---|---|---|
| EfficientNet-B0 (default) | 0.4472 | 0.2927 | 12 s |
| **ConvNeXt-Tiny** | **0.6873** | **0.5194** | 16 s |
| Swin Transformer-Tiny | 0.5269 | 0.3599 | 4 s |

![Model Architecture Comparison](images/model_comparison.png)

**Key finding:** ConvNeXt-Tiny outperformed EfficientNet-B0 by +0.240 mAP (+54%). Its larger 7×7 convolutional kernels capture richer spatial context compared to the 3×3/5×5 kernels in EfficientNet-B0, which is beneficial for fine-grained discrimination between visually similar knife categories. Swin Transformer-Tiny ranked second — its self-attention mechanism provides global context, and it evaluated the fastest due to its efficient windowed attention design.

---

## Section 2 — Data Augmentation Experiments

Starting from the default colour jittering, additional augmentation techniques were added one at a time, then combined.

### Individual augmentation techniques

| Configuration | Test mAP | Test F1 |
|---|---|---|
| Default (colour jitter only) | 0.4472 | 0.2927 |
| Default + Vertical Flip (p=0.5) | 0.0125 | 0.0001 |
| Default + Random Rotation (75°) | 0.0190 | 0.0016 |

Both individual augmentations severely degraded performance. Vertical flip is semantically inappropriate for knife images which have a consistent real-world orientation. Random rotation at 75° introduces distortions too extreme for a small model to generalise from in only 10 epochs.

### Best-performing combination

| Configuration | Test mAP | Test F1 |
|---|---|---|
| Rotation (10°) + Vertical Flip (p=0.2) | 0.4184 | 0.2591 |
| Default (baseline) | 0.4472 | 0.2927 |

**Key finding:** Reducing the rotation angle to 10° and the flip probability to 0.2 recovered most of the performance, but did not surpass the baseline within 10 epochs. The training loss was still decreasing at epoch 10, indicating augmented models require more epochs to converge — a known trade-off with data augmentation.

---

## Section 3 — Hyperparameter Exploration

### Learning Rate

EfficientNet-B0 was trained with four different learning rates. All other settings were held at default.

| Learning Rate | Test mAP | Test F1 |
|---|---|---|
| 0.000005 | 0.0955 | 0.0205 |
| 0.0001 | 0.1846 | 0.0800 |
| **0.00005 (default)** | **0.3951** | **0.2371** |
| 0.001 | 0.3619 | 0.2292 |

![Learning Rate Comparison](images/lr_comparison.png)

**Key finding:** lr=5e-5 was optimal. Very low learning rates (≤1e-5) failed to reach the loss minimum within 10 epochs. A high learning rate (0.001) trained rapidly but generalised poorly, converging to a sharp, less stable minimum. The loss curve for lr=0.001 (blue) dropped steeply then flatlined near zero, showing overfitting rather than generalisation.

### Batch Size

Using the best learning rate (lr=5e-5), four batch sizes were evaluated.

| Batch Size | Test mAP | Test F1 | Training Time |
|---|---|---|---|
| 64 | 0.3951 | 0.2371 | 6 min 16 s |
| 32 (default) | 0.4472 | 0.2927 | 6 min 57 s |
| 20 | 0.4502 | 0.2929 | 7 min 32 s |
| **10** | **0.4972** | **0.3589** | 9 min 11 s |

![Batch Size Comparison](images/bs_comparison.png)

**Key finding:** Smaller batch sizes consistently improved test mAP. Batch size 10 achieved the highest mAP of 0.4972 — a +11% improvement over the default (batch=32). Smaller batches introduce more gradient noise during training, which acts as an implicit regulariser, particularly beneficial for smaller datasets. The trade-off is longer training time per epoch.

---

## Experiment Configuration

All experiments were run using the university-provided training script. The baseline configuration (Section 1, Q1) is shown below; individual arguments were modified for each subsequent experiment as described above.

```bash
python Training.py \
  --model_mode tf_efficientnet_b0 \
  --dataset_location path/to/knife-dataset \
  --train_datacsv path/to/dataset/train.csv \
  --val_datacsv path/to/dataset/validation.csv \
  --saved_checkpoint_path Knife-EfficientNetB0 \
  --epochs 10 \
  --batch_size 32 \
  --n_classes 543 \
  --learning_rate 0.00005 \
  --resized_img_weight 224 \
  --resized_img_height 224 \
  --seed 0 \
  --brightness 0.2 \
  --contrast 0.2 \
  --saturation 0.2 \
  --hue 0.2 \
  --optim adam \
  --lr_scheduler CosineAnnealingLR
```

---

## Summary of Findings

| Factor Explored | Best Setting | Test mAP |
|---|---|---|
| Architecture | ConvNeXt-Tiny | **0.6873** |
| Augmentation | Default colour jitter only | 0.4472 |
| Learning rate | 5e-5 | 0.3951 |
| Batch size | 10 | 0.4972 |

The best single result across all experiments was **ConvNeXt-Tiny with default settings (mAP = 0.6873)**. Augmentation reduced performance within the 10-epoch budget; extending training would likely close this gap. Smaller batch sizes provided a consistent improvement for EfficientNet-B0 without any additional compute cost per epoch.

---

## Tools & Environment

| Tool | Purpose |
|---|---|
| Python / PyTorch | Model training and evaluation |
| EfficientNet-B0 | Default CNN backbone (`tf_efficientnet_b0` via timm) |
| ConvNeXt-Tiny | Best-performing architecture (`convnext_tiny` via timm) |
| Swin Transformer-Tiny | Vision transformer comparison (`swin_tiny_patch4_window7_224` via timm) |
| Google Colab | Training compute platform (GPU) |

---

## References

- Ding, X., et al. (2022). Scaling up your kernels to 31×31. *CVPR 2022*.
- Liu, Z., et al. (2022). A ConvNet for the 2020s. *CVPR 2022*.
- Liu, Z., et al. (2021). Swin Transformer: Hierarchical vision transformer using shifted windows. *ICCV 2021*.
- Masters, D., & Luschi, C. (2018). Revisiting small batch training for deep neural networks. *arXiv:1804.07612*.
- Mumuni, A., & Mumuni, F. (2022). Data augmentation: A comprehensive survey of modern approaches. *Array*, 16, 100258.

---

*MSc Artificial Intelligence, University of Surrey*
