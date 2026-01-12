import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import glob

# Style settings
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

def parse_eval_logs(log_dir):
    results = []
    
    # Regex to capture the dictionary at the end of the log
    # Example: Evaluation Results: {'rouge1': 0.51, ...}
    result_pattern = re.compile(r"Evaluation Results:\s*({.*})")
    
    for log_file in glob.glob(os.path.join(log_dir, "*.log")):
        filename = os.path.basename(log_file)
        
        # Determine Model and Experiment from filename
        model = "Unknown"
        experiment = "Unknown"
        
        if "Qwen" in filename:
            model = "Qwen2.5-7B"
        elif "gemma" in filename.lower():
            model = "Gemma-2-9b"
        elif "biomistral" in filename.lower():
            model = "BioMistral-7B"
            
        if "Baseline" in filename or "standard" in filename.lower():
            experiment = "Baseline"
        elif "Augmented" in filename:
            experiment = "Exp 2: Data Augmentation"
        elif "Filtered" in filename:
            experiment = "Exp 3: Data Filtering"
        elif "NEFTune" in filename:
            experiment = "Exp 4: NEFTune"
        elif "Minimal" in filename:
            experiment = "Exp 5: Minimal LoRA"
        elif "biomistral" in filename.lower():
            experiment = "Benchmark"
        
        # Determine strict category for checking off requirements
        if "base_model" in filename.lower():
             experiment = "Base Model (Pre-trained)"

        try:
            with open(log_file, 'r') as f:
                content = f.read()
                match = result_pattern.search(content)
                if match:
                    res_dict = eval(match.group(1)) # Safe eval for dict
                    
                    row = {
                        "Model": model,
                        "Experiment": experiment,
                        "Filename": filename,
                        "ROUGE-1": res_dict.get('rouge1', 0),
                        "ROUGE-2": res_dict.get('rouge2', 0),
                        "ROUGE-L": res_dict.get('rougeL', 0)
                    }
                    results.append(row)
        except Exception as e:
            print(f"Error parsing {filename}: {e}")
            
    return pd.DataFrame(results)

def parse_train_logs(log_dir):
    history = []
    
    # Pattern to find dicts with 'loss' and 'epoch'
    # It might be spread over lines in some logs, but usually one line per step
    
    for log_file in glob.glob(os.path.join(log_dir, "*.log")):
        filename = os.path.basename(log_file)
        
        model = "Binary"
        if "Qwen" in filename or "standard" in filename:
            model = "Qwen2.5-7B"
        elif "gemma" in filename.lower():
            model = "Gemma-2-9b"
            
        experiment = filename.replace(".log", "").replace("Qwen_", "").replace("gemma_", "").replace("exp_", "").replace("_", " ").title()
        
        with open(log_file, 'r') as f:
            for line in f:
                if "'loss':" in line and "'epoch':" in line:
                    try:
                        # Extract the dict part
                        # Warning: Sometimes lines have progress bars before the dict
                        # We look for the first '{' and last '}'
                        start = line.find('{')
                        end = line.rfind('}') + 1
                        if start != -1 and end != -1:
                            data_str = line[start:end]
                            data = eval(data_str)
                            
                            if 'loss' in data and 'epoch' in data:
                                history.append({
                                    "Model": model,
                                    "Experiment": experiment,
                                    "Epoch": data['epoch'],
                                    "Loss": data['loss']
                                })
                    except:
                        pass
                        
    return pd.DataFrame(history)

def generate_visualizations(eval_df, train_df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Comparison Table CSV/MD
    if not eval_df.empty:
        # Sort reasonably
        eval_df = eval_df.sort_values(by=["Model", "Experiment"])
        
        # Save CSV
        eval_df.to_csv(os.path.join(output_dir, "comparison_table.csv"), index=False, float_format="%.4f")
        
        # Save Markdown
        with open(os.path.join(output_dir, "comparison_table.md"), "w") as f:
            f.write(eval_df.to_markdown(index=False, floatfmt=".4f"))
            
        # 2. Bar Chart of ROUGE-1
        plt.figure(figsize=(12, 6))
        sns.barplot(data=eval_df, x="Experiment", y="ROUGE-1", hue="Model")
        plt.title("ROUGE-1 Score Comparison")
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "rouge_comparison.png"), dpi=300)
        plt.close()
        
        print(f"Generated evaluation table and chart in {output_dir}")

    # 3. Training Loss Curves
    if not train_df.empty:
        # We might have too many points, so we can smooth them or plot them all
        # To make it readable, we plot Qwen and Gemma separately or together depending on clutter
        
        # Plot Qwen
        qwen_df = train_df[train_df['Model'] == "Qwen2.5-7B"]
        if not qwen_df.empty:
            plt.figure(figsize=(10, 6))
            sns.lineplot(data=qwen_df, x="Epoch", y="Loss", hue="Experiment")
            plt.title("Qwen2.5-7B Training Loss")
            plt.ylabel("Loss")
            plt.xlabel("Epoch")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "qwen_training_loss.png"), dpi=300)
            plt.close()

        # Plot Gemma
        gemma_df = train_df[train_df['Model'] == "Gemma-2-9b"]
        if not gemma_df.empty:
            plt.figure(figsize=(10, 6))
            sns.lineplot(data=gemma_df, x="Epoch", y="Loss", hue="Experiment")
            plt.title("Gemma-2-9b Training Loss")
            plt.ylabel("Loss")
            plt.xlabel("Epoch")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "gemma_training_loss.png"), dpi=300)
            plt.close()
            
        print(f"Generated training loss plots in {output_dir}")

if __name__ == "__main__":
    LOGS_TRAIN = "logs/train"
    LOGS_EVAL = "logs/eval"
    OUTPUT_DIR = "results/plots"
    
    print("Parsing Evaluation Logs...")
    eval_df = parse_eval_logs(LOGS_EVAL)
    print(f"Found {len(eval_df)} evaluation records.")
    
    print("Parsing Training Logs...")
    train_df = parse_train_logs(LOGS_TRAIN)
    print(f"Found {len(train_df)} training records.")
    
    generate_visualizations(eval_df, train_df, OUTPUT_DIR)
