#!/bin/bash
# =============================================================================
# train.sh — Experiment Configuration
#
# Documents the hyperparameter configurations used across all experiments.
# The active command (Section 1, Q1 baseline) is uncommented; all others
# are commented out with their test-set results for reference.
#
# Usage:
#   Update DATASET, TRAIN_CSV, VAL_CSV to point to your local data paths,
#   then run: bash train.sh
#
# Note: Training.py is not included in this repository.
# =============================================================================

DATASET="path/to/knife-dataset"
TRAIN_CSV="path/to/dataset/train.csv"
VAL_CSV="path/to/dataset/validation.csv"

# =============================================================================
# SECTION 1 — Architecture Comparison
# Identical hyperparameters across all three runs; only --model_mode changes.
# =============================================================================

# Q1 — EfficientNet-B0 (default)   |  Test mAP: 0.4472  |  F1: 0.2927
python Training.py \
  --model_mode tf_efficientnet_b0 \
  --dataset_location "$DATASET" \
  --train_datacsv "$TRAIN_CSV" \
  --val_datacsv "$VAL_CSV" \
  --saved_checkpoint_path Knife-EfficientNetB0 \
  --epochs 10 \
  --batch_size 32 \
  --n_classes 543 \
  --learning_rate 0.00005 \
  --resized_img_weight 224 \
  --resized_img_height 224 \
  --seed 0 \
  --brightness 0.2 --contrast 0.2 --saturation 0.2 --hue 0.2 \
  --optim adam \
  --lr_scheduler CosineAnnealingLR

# Q2 — ConvNeXt-Tiny (best model)  |  Test mAP: 0.6873  |  F1: 0.5194
# python Training.py \
#   --model_mode convnext_tiny \
#   --dataset_location "$DATASET" \
#   --train_datacsv "$TRAIN_CSV" \
#   --val_datacsv "$VAL_CSV" \
#   --saved_checkpoint_path Knife-ConvNeXtTiny \
#   --epochs 10 \
#   --batch_size 32 \
#   --n_classes 543 \
#   --learning_rate 0.00005 \
#   --resized_img_weight 224 \
#   --resized_img_height 224 \
#   --seed 0 \
#   --brightness 0.2 --contrast 0.2 --saturation 0.2 --hue 0.2 \
#   --optim adam \
#   --lr_scheduler CosineAnnealingLR

# Q3 — Swin Transformer-Tiny       |  Test mAP: 0.5269  |  F1: 0.3599
# python Training.py \
#   --model_mode swin_tiny_patch4_window7_224 \
#   --dataset_location "$DATASET" \
#   --train_datacsv "$TRAIN_CSV" \
#   --val_datacsv "$VAL_CSV" \
#   --saved_checkpoint_path Knife-SwinTiny \
#   --epochs 10 \
#   --batch_size 32 \
#   --n_classes 543 \
#   --learning_rate 0.00005 \
#   --resized_img_weight 224 \
#   --resized_img_height 224 \
#   --seed 0 \
#   --brightness 0.2 --contrast 0.2 --saturation 0.2 --hue 0.2 \
#   --optim adam \
#   --lr_scheduler CosineAnnealingLR

# =============================================================================
# SECTION 2 — Data Augmentation (EfficientNet-B0)
# =============================================================================

# Q1a — Vertical Flip (p=0.5)      |  Test mAP: 0.0125  |  F1: 0.0001
# python Training.py \
#   --model_mode tf_efficientnet_b0 \
#   --dataset_location "$DATASET" \
#   --train_datacsv "$TRAIN_CSV" \
#   --val_datacsv "$VAL_CSV" \
#   --saved_checkpoint_path Knife-AugFlip \
#   --epochs 10 --batch_size 32 --n_classes 543 \
#   --learning_rate 0.00005 \
#   --resized_img_weight 224 --resized_img_height 224 --seed 0 \
#   --brightness 0.2 --contrast 0.2 --saturation 0.2 --hue 0.2 \
#   --vertical_flip 0.5 \
#   --optim adam --lr_scheduler CosineAnnealingLR

# Q2 — Best combination: Rotation(10°) + Flip(0.2) | mAP: 0.4184 | F1: 0.2591
# python Training.py \
#   --model_mode tf_efficientnet_b0 \
#   --dataset_location "$DATASET" \
#   --train_datacsv "$TRAIN_CSV" \
#   --val_datacsv "$VAL_CSV" \
#   --saved_checkpoint_path Knife-AugBest \
#   --epochs 10 --batch_size 32 --n_classes 543 \
#   --learning_rate 0.00005 \
#   --resized_img_weight 224 --resized_img_height 224 --seed 0 \
#   --brightness 0.2 --contrast 0.2 --saturation 0.2 --hue 0.2 \
#   --random_rotation 10 --vertical_flip 0.2 \
#   --optim adam --lr_scheduler CosineAnnealingLR

# =============================================================================
# SECTION 3 — Learning Rate & Batch Size (EfficientNet-B0)
# =============================================================================

# LR=0.001  (high — poor generalisation) |  Test mAP: 0.3619  |  F1: 0.2292
# python Training.py \
#   --model_mode tf_efficientnet_b0 \
#   --dataset_location "$DATASET" \
#   --train_datacsv "$TRAIN_CSV" \
#   --val_datacsv "$VAL_CSV" \
#   --saved_checkpoint_path Knife-LR001 \
#   --epochs 10 --batch_size 32 --n_classes 543 \
#   --learning_rate 0.001 \
#   --resized_img_weight 224 --resized_img_height 224 --seed 0 \
#   --brightness 0.2 --contrast 0.2 --saturation 0.2 --hue 0.2 \
#   --optim adam --lr_scheduler CosineAnnealingLR

# BS=10 (best batch size found)     |  Test mAP: 0.4972  |  F1: 0.3589
# python Training.py \
#   --model_mode tf_efficientnet_b0 \
#   --dataset_location "$DATASET" \
#   --train_datacsv "$TRAIN_CSV" \
#   --val_datacsv "$VAL_CSV" \
#   --saved_checkpoint_path Knife-BS10 \
#   --epochs 10 --batch_size 10 --n_classes 543 \
#   --learning_rate 0.00005 \
#   --resized_img_weight 224 --resized_img_height 224 --seed 0 \
#   --brightness 0.2 --contrast 0.2 --saturation 0.2 --hue 0.2 \
#   --optim adam --lr_scheduler CosineAnnealingLR
