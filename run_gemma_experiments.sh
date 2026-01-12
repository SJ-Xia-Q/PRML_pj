#!/bin/bash

# Create logs directory
mkdir -p logs/train

GEMMA_PATH="models/gemma-2-9b-it"

if [ ! -d "$GEMMA_PATH" ]; then
    echo "Error: Gemma model not found at $GEMMA_PATH"
    exit 1
fi


echo "Starting Gemma Experiments..."

# Experiment 1: Baseline for Gemma
echo "Running Exp 1 (Gemma): Baseline..."
python src/train.py \
    --model_path "$GEMMA_PATH" \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --output_dir results/gemma_exp_baseline \
    --num_epochs 3 2>&1 | tee logs/train/gemma_exp_baseline.log

# Experiment 2: Data Engineering - Prompt Augmentation
echo "Running Exp 2 (Gemma): Prompt Augmentation..."
python src/train.py \
    --model_path "$GEMMA_PATH" \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --data_mode augmented \
    --output_dir results/gemma_exp_data_augmented \
    --num_epochs 3 2>&1 | tee logs/train/gemma_exp_data_augmented.log

# Experiment 3: Data Engineering - Data Selection
echo "Running Exp 3 (Gemma): High Quality Filtering..."
python src/train.py \
    --model_path "$GEMMA_PATH" \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --data_mode filtered \
    --output_dir results/gemma_exp_data_filtered \
    --num_epochs 3 2>&1 | tee logs/train/gemma_exp_data_filtered.log

# Experiment 4: Training Technique - NEFTune
echo "Running Exp 4 (Gemma): NEFTune (Alpha=5)..."
python src/train.py \
    --model_path "$GEMMA_PATH" \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --neftune_noise_alpha 5.0 \
    --output_dir results/gemma_exp_neftune \
    --num_epochs 3 2>&1 | tee logs/train/gemma_exp_neftune.log

# Experiment 5: Training Technique - Minimal LoRA
echo "Running Exp 5 (Gemma): Minimal LoRA..."
python src/train.py \
    --model_path "$GEMMA_PATH" \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --target_modules_mode minimal \
    --output_dir results/gemma_exp_lora_minimal \
    --num_epochs 3 2>&1 | tee logs/train/gemma_exp_lora_minimal.log

echo "All Gemma experiments completed."


