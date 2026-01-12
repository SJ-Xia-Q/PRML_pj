import torch
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Set environment variable to disable tokenizers parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from src.config import Config
from src.dataset import load_and_process_data
from tqdm import tqdm
from rouge_score import rouge_scorer
import argparse

def evaluate_model(adapter_path=None, model_path=None):
    # Load data
    _, val_dataset = load_and_process_data()
    # Take a subset for quick evaluation if needed
    val_dataset = val_dataset.select(range(min(len(val_dataset), 50))) 
    
    # Determine base model path
    base_model_path = model_path if model_path else Config.MODEL_PATH
    
    # Check for Gemma/Mistral
    model_name_lower = base_model_path.lower()
    merge_system_prompt = "gemma" in model_name_lower or "mistral" in model_name_lower
    if merge_system_prompt:
        print(f"Detected Gemma/Mistral model ({base_model_path}). Merging system prompt into user message.")

    # Load model
    print(f"Loading model from {base_model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    if adapter_path:
        print(f"Loading adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path)
    
    # 初始化 ROUGE 打分器
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    predictions = []
    references = []
    
    print("Generating responses...")
    for example in tqdm(val_dataset):
        # Extract question and answer from messages
        # messages structure: system, user, assistant
        question = example['messages'][1]['content']
        reference = example['messages'][2]['content']
        
        if merge_system_prompt:
             user_content = f"{Config.SYSTEM_PROMPT}\n\n{question}"
             messages = [
                {"role": "user", "content": user_content}
            ]
        else:
            messages = [
                {"role": "system", "content": Config.SYSTEM_PROMPT},
                {"role": "user", "content": question}
            ]
        
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text], return_tensors="pt").to(Config.DEVICE)
        
        with torch.no_grad():
            generated_ids = model.generate(
                model_inputs.input_ids,
                attention_mask=model_inputs.attention_mask,
                pad_token_id=tokenizer.eos_token_id,
                max_new_tokens=512,
                do_sample=False # Greedy decoding for evaluation
            )
        
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        predictions.append(response)
        references.append(reference)
        
    # 手动计算平均 ROUGE 分数
    rouge_1_scores = []
    rouge_2_scores = []
    rouge_l_scores = []

    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        rouge_1_scores.append(scores['rouge1'].fmeasure)
        rouge_2_scores.append(scores['rouge2'].fmeasure)
        rouge_l_scores.append(scores['rougeL'].fmeasure)

    def safe_mean(lst):
        return sum(lst) / len(lst) if lst else 0.0

    results = {
        'rouge1': safe_mean(rouge_1_scores),
        'rouge2': safe_mean(rouge_2_scores),
        'rougeL': safe_mean(rouge_l_scores)
    }
    
    print("Evaluation Results:", results)
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Fine-tuned Model")
    parser.add_argument("--adapter_path", type=str, default=None, help="Path to LoRA adapter")
    parser.add_argument("--base_only", action="store_true", help="Evaluate only base model")
    parser.add_argument("--model_path", type=str, default=None, help="Path to base model")
    args = parser.parse_args()

    # Case 1: Base Only
    if args.base_only:
         print("Evaluating Base Model...")
         evaluate_model(adapter_path=None, model_path=args.model_path)
    
    # Case 2: Specific Adapter
    elif args.adapter_path:
        print(f"Evaluating Model from {args.adapter_path}...")
        evaluate_model(adapter_path=args.adapter_path, model_path=args.model_path)
        
    # Case 3: Default (Run both base and default output if no args provided)
    else:
        print("No arguments provided. Running default evaluation flow.")
        print("Evaluating Base Model...")
        evaluate_model(adapter_path=None, model_path=args.model_path)
        
        print(f"Evaluating Fine-tuned Model (Default: {Config.OUTPUT_DIR})...")
        evaluate_model(adapter_path=Config.OUTPUT_DIR, model_path=args.model_path)