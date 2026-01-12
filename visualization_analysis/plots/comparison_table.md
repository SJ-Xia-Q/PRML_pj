| Model         | Experiment               | Filename                            |   ROUGE-1 |   ROUGE-2 |   ROUGE-L |
|:--------------|:-------------------------|:------------------------------------|----------:|----------:|----------:|
| BioMistral-7B | Benchmark                | benchmark_biomistral.log            |    0.2971 |    0.0845 |    0.1793 |
| Gemma-2-9b    | Base Model (Pre-trained) | gemma_base_model.log                |    0.2751 |    0.0652 |    0.1616 |
| Gemma-2-9b    | Baseline                 | gemma_eval_GemmaBaseline.log        |    0.4653 |    0.2864 |    0.3580 |
| Gemma-2-9b    | Exp 2: Data Augmentation | gemma_eval_GemmaExp2Augmented.log   |    0.4776 |    0.2868 |    0.3578 |
| Gemma-2-9b    | Exp 3: Data Filtering    | gemma_eval_GemmaExp3Filtered.log    |    0.4188 |    0.2359 |    0.2981 |
| Gemma-2-9b    | Exp 4: NEFTune           | gemma_eval_GemmaExp4NEFTune.log     |    0.4999 |    0.3019 |    0.3747 |
| Gemma-2-9b    | Exp 5: Minimal LoRA      | gemma_eval_GemmaExp5MinimalLoRA.log |    0.4204 |    0.2410 |    0.3135 |
| Qwen2.5-7B    | Base Model (Pre-trained) | Qwen_base_model.log                 |    0.3473 |    0.0967 |    0.1933 |
| Qwen2.5-7B    | Baseline                 | Qwen_eval_BaselineStandard.log      |    0.5168 |    0.3179 |    0.3815 |
| Qwen2.5-7B    | Exp 2: Data Augmentation | Qwen_eval_Exp2DataAugmented.log     |    0.4895 |    0.2830 |    0.3534 |
| Qwen2.5-7B    | Exp 3: Data Filtering    | Qwen_eval_Exp3DataFiltered.log      |    0.4350 |    0.2331 |    0.2926 |
| Qwen2.5-7B    | Exp 4: NEFTune           | Qwen_eval_Exp4NEFTune.log           |    0.4918 |    0.2861 |    0.3656 |
| Qwen2.5-7B    | Exp 5: Minimal LoRA      | Qwen_eval_Exp5MinimalLoRA.log       |    0.4435 |    0.2435 |    0.3200 |