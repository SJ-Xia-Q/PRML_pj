# Paper Outline: Optimizing General-Purpose LLMs for Medical QA

## Title
**Optimizing General-Purpose LLMs for Medical QA: A Comparative Study of Fine-Tuning Strategies on Qwen2.5 and Gemma-2**

## Abstract
*   **Problem:** General-purpose LLMs lack specific medical domain knowledge, while training medical models from scratch is computationally expensive.
*   **Method:** We explore Parameter-Efficient Fine-Tuning (PEFT/LoRA) on state-of-the-art general instruction models (Qwen2.5-7B, Gemma-2-9b) using the MedQuad dataset. We compare various strategies: Data Augmentation, Data Filtering, and Noisy Embedding Fine-Tuning (NEFTune).
*   **Result:** Our fine-tuned Qwen2.5-7B achieves a ROUGE-1 score of **0.5168**, significantly outperforming the domain-specific benchmark BioMistral-7B (0.2971). We also find that NEFTune significantly boosts the performance of the Gemma-2 architecture (+3.5 points).
*   **Contribution:** We demonstrate that fine-tuning general-purpose instruct models is a cost-effective alternative to domain-specific pre-training for Medical QA tasks.

## 1. Introduction
*   **Background:** The rise of LLMs in healthcare. The need for accurate, concise, and safe medical advice.
*   **Gap:** Existing general models (like GPT-4) are closed-source/expensive. Open-source medical models (like BioMistral) often require massive compute for continuous pre-training.
*   **Research Question:** Can we achieve SOTA medical performance on consumer-grade hardware (single GPU) by fine-tuning general "Instruct" models?
    *   *Sub-question 1:* Is 16k data enough for 7B/9B models? (Yes, for LoRA).
    *   *Sub-question 2:* Which fine-tuning strategy (Augmentation vs. Regularization) works best?
*   **Paper Structure:** Outline the following sections.

## 2. Related Work
*   **LLMs in Medicine:** MedPaLM, BioBERT, BioMistral. Discuss the trend from discriminative models (BERT) to generative models (GPT).
*   **Instruction Tuning:** Explain that we use "Instruction Tuning" to adapt models to the QA format. Contrast Base models vs. Instruct models (Why we chose Instruct: faster convergence, better chat capability).
*   **PEFT & LoRA:** Brief technical background on Low-Rank Adaptation.

## 3. Methodology
*   **3.1 Data Preparation:**
    *   **Source:** MedQuad dataset (16,407 pairs).
    *   **Preprocessing:** converting to ChatML format (`<|im_start|>user...`), handling system prompts.
    *   **Strategies implemented:**
        *   *Standard:* Full dataset.
        *   *Augmented:* Rewriting prompts to increase diversity.
        *   *Filtered:* Selecting high-quality subset based on length/perplexity.
*   **3.2 Models:**
    *   **Qwen2.5-7B-Instruct:** Strong multilingual & reasoning base.
    *   **Gemma-2-9b-it:** Google's latest open model, larger parameter count.
    *   **Baseline Benchmark:** BioMistral-7B.
*   **3.3 Fine-tuning Setup:**
    *   **LoRA Config:** Rank=64, Alpha=16, Target Modules=`all-linear` vs `minimal (q,v)`.
    *   **Training Dynamics:** `AdamW_torch`, `Cosine Schedule`, `NEFTune` (Noise Alpha=5).

## 4. Experiment & Analysis
*   **4.1 Experimental Setup:**
    *   Hardware: Single NVIDIA RTX 4090D (24GB).
    *   Metrics: ROUGE-1, ROUGE-2, ROUGE-L.
*   **4.2 Main Results (Quantitative):**
    *   **Table 1:** Comparison of ROUGE scores across all experiments (Qwen vs Gemma vs BioMistral).
    *   **Key Finding 1:** Fine-tuned general models >> Domain Specific Base Model (BioMistral).
    *   **Key Finding 2:** Qwen2.5 performs best overall (0.517).
*   **4.3 Analysis of Strategies (Ablation Studies):**
    *   **Effect of NEFTune:** Show bar chart. Discuss why it helped Gemma (regularization prevents overfitting on small data) but not Qwen (Qwen might be already robust).
    *   **Effect of Data Filtering:** Filtering reduced performance. Conclusion: On small datasets (16k), Volume/Diversity is more important than strict quality filtering.
    *   **Effect of Module Targeting:** Full modules > Minimal (q,v), but minimal is surprisingly competitive.

## 5. Discussion
*   **Why Instruct Models?** Discuss the "Alignment Tax" vs "Knowledge Injection". Starting from an Instruct model saved us from teaching the model *how to speak*, allowing it to focus on *what to say*.
*   **Sample Efficiency:** 16k examples proving sufficient for Domain Adaptation via LoRA.
*   **Future Work:** DPO (Direct Preference Optimization), RAG integration.

## 6. Conclusion
*   Summary of achievements.
*   Final takeaway: Cost-effective medical LLMs are accessible via LoRA fine-tuning of strong general baselines.

## References
*   (Will be added to .bib file)
