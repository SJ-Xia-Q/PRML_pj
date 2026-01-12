#!/bin/bash

# Create logs directory
mkdir -p logs/train

echo "Starting Advanced Experiments for Qwen2.5..."

# Experiment 1: Baseline (Standard Data, LoRA 64, Full Modules)
# Depending on whether you already have this from the initial run.
# If you need to re-run it:
# echo "Running Exp 1: Baseline..."
# python src/train.py --output_dir results/qwen2.5-med-qa --num_epochs 3 2>&1 | tee logs/train/exp_baseline.log

# Experiment 2: Data Engineering - Prompt Augmentation
echo "Running Exp 2: Prompt Augmentation..."
python src/train.py \
    --data_mode augmented \
    --output_dir results/exp_data_augmented \
    --num_epochs 3 2>&1 | tee logs/train/exp_data_augmented.log

# Experiment 3: Data Engineering - Data Selection (High Quality/Long Answers)
echo "Running Exp 3: High Quality Filtering..."
python src/train.py \
    --data_mode filtered \
    --output_dir results/exp_data_filtered \
    --num_epochs 3 2>&1 | tee logs/train/exp_data_filtered.log

# Experiment 4: Training Technique - NEFTune (Noisy Embedding)
echo "Running Exp 4: NEFTune (Alpha=5)..."
python src/train.py \
    --neftune_noise_alpha 5.0 \
    --output_dir results/exp_neftune \
    --num_epochs 3 2>&1 | tee logs/train/exp_neftune.log

# Experiment 5: Training Technique - Parameter Efficiency (Target Modules)
echo "Running Exp 5: Minimal LoRA (q,v only)..."
python src/train.py \
    --target_modules_mode minimal \
    --output_dir results/exp_lora_minimal \
    --num_epochs 3 2>&1 | tee logs/train/exp_lora_minimal.log

echo "All Qwen advanced experiments completed."
