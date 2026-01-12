import torch
import sys
import os
import argparse

# 1. 优化显存分配策略
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Add project root to sys.path to allow running script directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig
)
from peft import LoraConfig, prepare_model_for_kbit_training
# 引入 SFTConfig
from trl import SFTTrainer, SFTConfig
from src.config import Config
from src.dataset import load_and_process_data

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5 on Medical QA")
    # Data Engineering Args
    parser.add_argument("--data_fraction", type=float, default=1.0, help="Fraction of dataset to use")
    parser.add_argument("--data_mode", type=str, default="standard", choices=["standard", "augmented", "filtered"], 
                        help="Data Engineering Mode: standard, augmented (varied prompts), filtered (high-quality)")
    
    # Model Selection Args
    parser.add_argument("--model_path", type=str, default=Config.MODEL_PATH, help="Path to base model")
    parser.add_argument("--max_seq_length", type=int, default=Config.MAX_SEQ_LENGTH, help="Max sequence length")

    # Training Technique Args
    parser.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE, help="Per device train batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=Config.GRADIENT_ACCUMULATION_STEPS, help="Gradient accumulation steps")
    parser.add_argument("--lora_r", type=int, default=Config.LORA_R, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=Config.LORA_ALPHA, help="LoRA alpha")
    parser.add_argument("--learning_rate", type=float, default=Config.LEARNING_RATE, help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=Config.NUM_TRAIN_EPOCHS, help="Number of training epochs")
    parser.add_argument("--neftune_noise_alpha", type=float, default=None, help="NEFTune noise alpha. Try 5.0 for better generalization.")
    parser.add_argument("--target_modules_mode", type=str, default="full", choices=["full", "minimal"], 
                        help="LoRA target modules: full (all linear) or minimal (q, v only)")

    # Output Arg
    parser.add_argument("--output_dir", type=str, default=Config.OUTPUT_DIR, help="Output directory")
    
    return parser.parse_args()

def train():
    args = parse_args()
    
    # Update Config dynamically
    Config.LORA_R = args.lora_r
    Config.LORA_ALPHA = args.lora_alpha
    Config.LEARNING_RATE = args.learning_rate
    Config.NUM_TRAIN_EPOCHS = args.num_epochs
    Config.BATCH_SIZE = args.batch_size
    Config.GRADIENT_ACCUMULATION_STEPS = args.gradient_accumulation_steps
    Config.OUTPUT_DIR = args.output_dir
    Config.MODEL_PATH = args.model_path # Update model path if provided
    Config.MAX_SEQ_LENGTH = args.max_seq_length
    
    print("=" * 40)
    print(f"Starting Experiment: {args.output_dir}")
    print(f"  Model: {Config.MODEL_PATH}")
    print(f"  Max Seq Length: {Config.MAX_SEQ_LENGTH}")
    print(f"  Data Fraction: {args.data_fraction}")
    print(f"  Data Mode: {args.data_mode}")
    print(f"  Batch Size: {Config.BATCH_SIZE}")
    print(f"  Grad Accum Steps: {Config.GRADIENT_ACCUMULATION_STEPS}")
    print(f"  LoRA Rank: {args.lora_r}")
    print(f"  NEFTune Alpha: {args.neftune_noise_alpha}")
    print(f"  Target Modules Mode: {args.target_modules_mode}")
    print("=" * 40)

    # Determine if system prompt needs to be merged (for Gemma/Mistral)
    model_name_lower = Config.MODEL_PATH.lower()
    merge_system_prompt = "gemma" in model_name_lower or "mistral" in model_name_lower
    if merge_system_prompt:
        print("Detected Gemma/Mistral model. Merging system prompt into user message.")

    # 1. Load Data
    print("Loading data...")
    train_dataset, val_dataset = load_and_process_data(
        data_fraction=args.data_fraction, 
        data_mode=args.data_mode,
        merge_system_prompt=merge_system_prompt
    )
    
    # 2. Load Tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_PATH, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 3. Load Model with Quantization
    print("Loading model...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        Config.MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    model = prepare_model_for_kbit_training(model)
    
    # 4. LoRA Config: Select Target Modules
    if args.target_modules_mode == "minimal":
        target_modules = ["q_proj", "v_proj"]
    else:
        # Default Full: "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        target_modules = Config.TARGET_MODULES 

    peft_config = LoraConfig(
        r=Config.LORA_R,
        lora_alpha=Config.LORA_ALPHA,
        lora_dropout=Config.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules
    )
    
    # 5. Training Arguments
    training_args = SFTConfig(
        output_dir=Config.OUTPUT_DIR,
        per_device_train_batch_size=Config.BATCH_SIZE,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=Config.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=Config.LEARNING_RATE,
        logging_steps=Config.LOGGING_STEPS,
        num_train_epochs=Config.NUM_TRAIN_EPOCHS,
        save_steps=Config.SAVE_STEPS,
        eval_strategy="steps",
        eval_steps=Config.EVAL_STEPS,
        warmup_ratio=Config.WARMUP_RATIO,
        fp16=True,
        optim="adamw_torch",
        report_to="none",
        max_length=Config.MAX_SEQ_LENGTH,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # Fancy Training Technique: NEFTune
        neftune_noise_alpha=args.neftune_noise_alpha
    )
    
    # 6. Trainer
    
    # Define formatting function
    def formatting_prompts_func(example):
        output_texts = []
        msgs = example['messages']
        
        # 兼容性处理
        if isinstance(msgs, list) and len(msgs) > 0 and isinstance(msgs[0], dict):
            msgs = [msgs]
            
        for conversation in msgs:
            text = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
            output_texts.append(text)
            
        return output_texts

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=peft_config,
        processing_class=tokenizer, 
        args=training_args,
        formatting_func=formatting_prompts_func
    )
    
    print("Starting training...")
    trainer.train()
    
    print("Saving model...")
    trainer.save_model(Config.OUTPUT_DIR)
    
if __name__ == "__main__":
    train()
