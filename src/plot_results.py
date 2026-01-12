import json
import matplotlib.pyplot as plt
import os
import argparse

def plot_training_loss(output_dirs, labels, save_name="loss_comparison.png"):
    plt.figure(figsize=(10, 6))
    
    for info, label in zip(output_dirs, labels):
        log_hist_path = os.path.join(info, "checkpoint-100", "trainer_state.json") # Try finding in a checkpoint if final not there? 
        # Actually usually it's in final dir/trainer_state.json
        final_log = os.path.join(info, "trainer_state.json")
        
        if not os.path.exists(final_log):
            print(f"Warning: Could not find log for {label} at {final_log}")
            continue
            
        with open(final_log, 'r') as f:
            data = json.load(f)
            
        history = data['log_history']
        steps = []
        losses = []
        for entry in history:
            if 'loss' in entry and 'step' in entry:
                steps.append(entry['step'])
                losses.append(entry['loss'])
        
        plt.plot(steps, losses, label=label)
        
    plt.xlabel('Training Steps')
    plt.ylabel('Training Loss')
    plt.title('Training Loss Comparison')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_name)
    print(f"Saved loss plot to {save_name}")

def plot_metrics(metrics_dict, save_name="rouge_comparison.png"):
    # metrics_dict structure: {'Model Name': {'rouge1': 0.X, 'rouge2': 0.X, 'rougeL': 0.X}}
    import numpy as np
    
    models = list(metrics_dict.keys())
    rouge1 = [metrics_dict[m]['rouge1'] for m in models]
    rouge2 = [metrics_dict[m]['rouge2'] for m in models]
    rougeL = [metrics_dict[m]['rougeL'] for m in models]
    
    x = np.arange(len(models))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width, rouge1, width, label='Rouge-1')
    rects2 = ax.bar(x, rouge2, width, label='Rouge-2')
    rects3 = ax.bar(x + width, rougeL, width, label='Rouge-L')
    
    ax.set_ylabel('Scores')
    ax.set_title('Evaluation Metrics Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    
    ax.bar_label(rects1, padding=3, fmt='%.2f')
    ax.bar_label(rects2, padding=3, fmt='%.2f')
    ax.bar_label(rects3, padding=3, fmt='%.2f')
    
    fig.tight_layout()
    plt.savefig(save_name)
    print(f"Saved metrics plot to {save_name}")

if __name__ == "__main__":
    # Example usage for manual run
    pass
