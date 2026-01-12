#!/bin/bash

# Create logs directory
mkdir -p logs/eval

BIOMISTRAL_PATH="models/BioMistral-7B"

echo "==========================================="
echo "Evaluating Benchmark Model: BioMistral-7B"
echo "==========================================="

if [ -d "$BIOMISTRAL_PATH" ]; then
    # Note: src/run_evaluation.py now automatically handles system prompt merging for 'mistral' models
    python src/run_evaluation.py \
        --model_path "$BIOMISTRAL_PATH" \
        --base_only 2>&1 | tee logs/eval/benchmark_biomistral.log
else
    echo "Error: BioMistral model not found at $BIOMISTRAL_PATH"
fi
