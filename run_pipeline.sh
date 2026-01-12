#!/bin/bash

# 1. Train the model
echo "Starting training..."
python3 -u src/train.py 2>&1 | tee train.log

# 2. Evaluate the model
echo "Starting evaluation..."
# You might need to edit src/run_evaluation.py to point to the correct adapter path if you want to evaluate the fine-tuned model automatically
python3 -u src/run_evaluation.py 2>&1 | tee evaluate.log
