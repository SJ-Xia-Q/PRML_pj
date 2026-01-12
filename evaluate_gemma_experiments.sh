#!/bin/bash

# Create logs directory
mkdir -p logs/eval

GEMMA_PATH="models/gemma-2-9b-it"

# Define experiments
declare -A experiments
experiments=(
    ["Gemma Baseline"]="results/gemma_exp_baseline"
    ["Gemma Exp 2: Augmented"]="results/gemma_exp_data_augmented"
    ["Gemma Exp 3: Filtered"]="results/gemma_exp_data_filtered"
    ["Gemma Exp 4: NEFTune"]="results/gemma_exp_neftune"
    ["Gemma Exp 5: Minimal LoRA"]="results/gemma_exp_lora_minimal"
)

# Order
order=("Gemma Baseline" "Gemma Exp 2: Augmented" "Gemma Exp 3: Filtered" "Gemma Exp 4: NEFTune" "Gemma Exp 5: Minimal LoRA")

echo "==========================================="
echo "Starting Gemma Batch Evaluation..."
echo "==========================================="

echo "-------------------------------------------"
echo "Evaluating: Gemma Base Model"
python src/run_evaluation.py --model_path "$GEMMA_PATH" --base_only 2>&1 | tee logs/eval/gemma_base_model.log
echo "-------------------------------------------"
echo ""

for name in "${order[@]}"; do
    path="${experiments[$name]}"
    echo "-------------------------------------------"
    echo "Evaluating: $name"
    echo "Path: $path"
    
    safe_name=$(echo "$name" | tr -cd '[:alnum:]_-')
    
    if [ -d "$path" ]; then
        python src/run_evaluation.py \
            --model_path "$GEMMA_PATH" \
            --adapter_path "$path" 2>&1 | tee "logs/eval/gemma_eval_${safe_name}.log"
    else
        echo "Error: Directory $path not found. Skipping."
    fi
    echo "-------------------------------------------"
    echo ""
done
