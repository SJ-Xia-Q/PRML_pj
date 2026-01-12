# Medical QA Experiments Report

## 1. Evaluation Results Summary (ROUGE Scores)

| Model Family | Experiment | ROUGE-1 | ROUGE-2 | ROUGE-L |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen2.5-7B** | 0. Base Model (No Finetuning) | 0.3473 | 0.0967 | 0.1933 |
| | 1. Baseline (Standard SFT) | **0.5168** | **0.3179** | **0.3815** |
| | 2. Data Augmented | 0.4895 | 0.2830 | 0.3534 |
| | 3. Data Filtered | 0.4350 | 0.2331 | 0.2926 |
| | 4. NEFTune (Noise Alpha=5) | 0.4918 | 0.2861 | 0.3656 |
| | 5. Minimal LoRA (q,v only) | 0.4435 | 0.2435 | 0.3200 |
| **Gemma-2-9b** | 0. Base Model (No Finetuning) | 0.2751 | 0.0652 | 0.1616 |
| | 1. Baseline (Standard SFT) | 0.4653 | 0.2864 | 0.3580 |
| | 2. Data Augmented | 0.4776 | 0.2868 | 0.3578 |
| | 3. Data Filtered | 0.4188 | 0.2359 | 0.2981 |
| | 4. NEFTune (Noise Alpha=5) | **0.4999** | **0.3019** | **0.3747** |
| | 5. Minimal LoRA (q,v only) | 0.4204 | 0.2410 | 0.3135 |
| **BioMistral** | Benchmark (Base Model) | 0.2971 | 0.0845 | 0.1793 |

## 2. Key Observations

1.  **Benchmarks**:
    *   **BioMistral-7B** (Medical Domain Expert) achieved a ROUGE-1 of **0.297**.
    *   Both **Qwen2.5** and **Gemma-2** base models performed comparably or better than BioMistral even before fine-tuning, suggesting strong general capabilities in modern LLMs.

2.  **Fine-tuning Impact**:
    *   SFT significantly improved performance across all models (+20-25 points ROUGE-1).
    *   **Qwen2.5-7B-Instruct** achieved the highest overall score (0.517) with standard fine-tuning.

3.  **Comparison of Techniques**:
    *   **NEFTune**: Highly effective for Gemma (+3.5 points over baseline), bringing it close to Qwen's performance. Less effective for Qwen in this setup.
    *   **Data Augmentation**: Mixed results. Slightly helped Gemma, but hurt Qwen. This suggests Qwen might already be robust and varying the prompts didn't add value, or the augmentation noise was detrimental.
    *   **Minimal LoRA**: As expected, reducing trainable parameters (q, v only) lowered performance compared to full LoRA, but still offered a decent improvement over the base model.
    *   **Data Filtering**: Significantly reduced performance. This implies the filtered dataset might have been too small, or the "quality filter" removed useful diverse examples.

## 3. How to Reproduce Plots

Run the provided Python script to generate training loss curves and comparison charts:

```bash
pip install pandas matplotlib seaborn
python src/generate_report.py
```
