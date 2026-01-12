import torch
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from src.config import Config

def load_model(adapter_path=None):
    print("Loading base model...")
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        Config.MODEL_PATH,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    if adapter_path:
        print(f"Loading adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path)
        
    return model, tokenizer

def generate_response(model, tokenizer, question):
    messages = [
        {"role": "system", "content": Config.SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(Config.DEVICE)
    
    generated_ids = model.generate(
        model_inputs.input_ids,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

if __name__ == "__main__":
    # Example usage
    # To use the fine-tuned model, point adapter_path to the checkpoint folder or final output dir
    # adapter_path = Config.OUTPUT_DIR 
    adapter_path = None # Set to None to test base model
    
    model, tokenizer = load_model(adapter_path)
    
    questions = [
        "What are the symptoms of Lymphocytic Choriomeningitis (LCM)?",
        "How to treat a headache?"
    ]
    
    for q in questions:
        print(f"\nQuestion: {q}")
        response = generate_response(model, tokenizer, q)
        print(f"Answer: {response}")
