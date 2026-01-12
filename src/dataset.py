import sys
import os
import random

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.config import Config
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset

# Fancy Data Engineering: 多样化 System Prompts
SYSTEM_PROMPTS_POOL = [
    "You are a helpful medical assistant. Answer the user's medical questions accurately and concisely.",
    "You are an experienced doctor interacting with a patient. Provide professional, detailed, and empathetic medical advice.",
    "You are a medical knowledge base. Explain complex medical concepts in simple terms for the general public.",
    "As a specialized healthcare consultant, analyze the following medical query and provide a structured response."
]

def load_and_process_data(data_fraction=1.0, data_mode="standard", config=None, merge_system_prompt=False):
    """
    Args:
        data_fraction (float): Fraction of data to use.
        data_mode (str): 'standard', 'augmented' (varied prompts), 'filtered' (long/high-quality only).
        config: Config object or class from which to get paths. If None, uses src.config.Config
        merge_system_prompt (bool): If True, prepends system prompt to the user message (for models like Gemma/BioMistral).
    """
    if config is None:
        config = Config

    # Load CSV
    df = pd.read_csv(config.DATA_PATH)
    
    # Basic cleaning if necessary
    df = df.dropna(subset=['Question', 'Answer'])
    
    # Data Engineering: Data Selection Strategy
    if data_mode == "filtered":
        # 假设：更长的回答通常包含更丰富的医学细节
        # 策略：保留长度在前 50% 的样本
        median_length = df['Answer'].str.len().median()
        initial_len = len(df)
        df = df[df['Answer'].str.len() >= median_length]
        print(f"Data Engineering (Filtered): Removed short answers. Keep > {median_length} chars. {initial_len} -> {len(df)}")
    
    # Data Engineering Experiment: Subsample data
    if data_fraction < 1.0:
        df = df.sample(frac=data_fraction, random_state=42)
        print(f"Data Engineering: Subsampled data to {data_fraction*100}% (Size: {len(df)})")
    
    # Split into train and validation
    train_df, val_df = train_test_split(df, test_size=0.05, random_state=42)
    
    # Convert to HuggingFace Dataset
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)
    
    def format_chat(example):
        # Data Engineering: Prompt Augmentation
        if data_mode == "augmented":
            # 随机选择一种角色设定
            sys_prompt = random.choice(SYSTEM_PROMPTS_POOL)
        else:
            sys_prompt = config.SYSTEM_PROMPT
            
        if merge_system_prompt:
            # For models like Gemma/Mistral that don't support system role
            user_content = f"{sys_prompt}\n\n{example['Question']}"
            messages = [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": example['Answer']}
            ]
        else:
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": example['Question']},
                {"role": "assistant", "content": example['Answer']}
            ]
        return {"messages": messages}
    
    train_dataset = train_dataset.map(format_chat, remove_columns=train_dataset.column_names)
    val_dataset = val_dataset.map(format_chat, remove_columns=val_dataset.column_names)
    
    return train_dataset, val_dataset

if __name__ == "__main__":
    train_data, val_data = load_and_process_data()
    print(f"Train size: {len(train_data)}")
    print(f"Val size: {len(val_data)}")
    print("Sample:", train_data[0])
