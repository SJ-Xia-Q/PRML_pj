#!/bin/bash

# Create logs directory
mkdir -p logs/eval

# Define experiments
declare -A experiments
experiments=(
    ["Baseline (Standard)"]="results/qwen2.5-med-qa"
    ["Exp 2: Data Augmented"]="results/exp_data_augmented"
    ["Exp 3: Data Filtered"]="results/exp_data_filtered"
    ["Exp 4: NEFTune"]="results/exp_neftune"
    ["Exp 5: Minimal LoRA"]="results/exp_lora_minimal"
)

# Order
order=("Baseline (Standard)" "Exp 2: Data Augmented" "Exp 3: Data Filtered" "Exp 4: NEFTune" "Exp 5: Minimal LoRA")

echo "==========================================="
echo "Starting Batch Evaluation for Qwen2.5..."
echo "==========================================="

echo "-------------------------------------------"
echo "Evaluating: Base Model (No Finetuning)"
python src/run_evaluation.py --base_only 2>&1 | tee logs/eval/qwen_base_model.log
echo "-------------------------------------------"
echo ""

for name in "${order[@]}"; do
    path="${experiments[$name]}"
    echo "-------------------------------------------"
    echo "Evaluating: $name"
    echo "Path: $path"
    
    safe_name=$(echo "$name" | tr -cd '[:alnum:]_-')
    
    if [ -d "$path" ]; then
        python src/run_evaluation.py --adapter_path "$path" 2>&1 | tee "logs/eval/eval_qwen_${safe_name}.log"
    else
        echo "Error: Directory $path not found. Skipping."
    fi
    echo "-------------------------------------------"
    echo ""
done

echo "==========================================="
echo "Batch Evaluation Completed."
echo "==========================================="
