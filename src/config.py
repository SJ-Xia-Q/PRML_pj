import os
import torch

class Config:
    # Paths
    DATA_PATH = "data/medDataset_processed.csv"
    MODEL_PATH = "models/Qwen2.5-7B-Instruct"
    OUTPUT_DIR = "results/qwen2.5-med-qa"
    
    # Training Hyperparameters
    MAX_SEQ_LENGTH = 1024 # Adjust based on GPU memory
    LEARNING_RATE = 2e-4
    BATCH_SIZE = 4 # Adjust based on GPU memory
    GRADIENT_ACCUMULATION_STEPS = 4
    NUM_TRAIN_EPOCHS = 3
    LOGGING_STEPS = 10
    SAVE_STEPS = 100
    EVAL_STEPS = 100
    WARMUP_RATIO = 0.03
    
    # LoRA Hyperparameters
    LORA_R = 64
    LORA_ALPHA = 16
    LORA_DROPOUT = 0.1
    TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    
    # System Prompt
    SYSTEM_PROMPT = "You are a helpful medical assistant. Answer the user's medical questions accurately and concisely."
    
    # Device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
