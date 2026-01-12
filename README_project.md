# Medical QA Fine-tuning Project

This project fine-tunes the Qwen2.5-7B-Instruct model on a Medical QA dataset.

## Project Structure

- `data/`: Contains the dataset (`medDataset_processed.csv`).
- `models/`: Contains the base model (`Qwen2.5-7B-Instruct`).
- `src/`: Source code.
  - `config.py`: Configuration parameters (paths, hyperparameters).
  - `dataset.py`: Data loading and preprocessing.
  - `train.py`: Training script using LoRA and SFTTrainer.
  - `inference.py`: Script to run inference with the model.
  - `run_evaluation.py`: Script to evaluate the model using ROUGE score.
- `results/`: Directory where trained models and logs will be saved.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install pandas scikit-learn evaluate rouge_score
   ```

## Usage

### 1. Configuration
Edit `src/config.py` to adjust hyperparameters like batch size, learning rate, or LoRA settings.

### 2. Training
Run the training script:
```bash
python src/train.py
```
This will save the fine-tuned adapter in `results/qwen2.5-med-qa`.

### 3. Evaluation
Run the evaluation script:
```bash
python src/run_evaluation.py
```
By default, it evaluates the base model. To evaluate the fine-tuned model, edit `src/run_evaluation.py` and uncomment the lines at the bottom.

### 4. Inference
Run the inference script to test the model with custom questions:
```bash
python src/inference.py
```

## Report Writing
The code is structured to help you write your report:
- **Data Engineering**: See `src/dataset.py` for how data is formatted.
- **Model Selection**: `src/train.py` shows how Qwen2.5 is loaded with 4-bit quantization.
- **Training Techniques**: `src/train.py` implements LoRA (Low-Rank Adaptation) for efficient fine-tuning.
- **Evaluation**: `src/run_evaluation.py` provides ROUGE metrics.
