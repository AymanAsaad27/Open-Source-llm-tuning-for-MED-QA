# Fine-Tuning Open-Source LLMs for Medical Question Answering

**Author:** Ayman Asaad
**University:** Sichuan University — College of Software Engineering  
**Year:**  2022-2026

---

## What This Project Does

This project systematically compares five fine-tuning methods for making
open-source large language models (LLMs) better at answering medical
multiple-choice questions — all on a single consumer GPU (NVIDIA RTX 3090).

We trained and evaluated two models:
- **Mistral-7B-Instruct-v0.2** (Mistral AI)
- **LLaMA-3-8B-Instruct** (Meta AI)

Using five training paradigms:
- **SFT** — Supervised Fine-Tuning (3 data scales)
- **DPO** — Direct Preference Optimisation (2 variants)
- **ORPO** — Odds Ratio Preference Optimisation
- **GRPO** — Group Relative Policy Optimisation
- **RAG** — Retrieval-Augmented Generation (4 k values)

Evaluated on:
- **MedMCQA** — 182,822 Indian medical exam questions (training + validation)
- **MedQA-USMLE** — 500 US medical licensing exam questions (generalisation test)

**Best result:** RAG 182k k=3 → **57.8% Mistral** / **62.6% LLaMA**

---

## Key Findings

| Finding | Result |
|---|---|
| RAG beats all parametric methods | +5.5pp over best fine-tuned (p<0.001) |
| ORPO beats SFT at half the memory | +0.5pp Mistral / +1.0pp LLaMA |
| DPO hard negatives backfire | 36.6% — worse than 43.1% baseline |
| SFT saturates at 30k samples | 30k→100k adds only −0.1pp |
| Stronger models benefit less from RAG | LLaMA +1.4pp vs Mistral +5.5pp |

---

## Repository Structure

```
medical_qa_thesis/
│
├── app.py                  # Main Gradio demo — side-by-side comparison
├── app_mistral.py          # Mistral-specific demo app (port 7860)
├── app_llama.py            # LLaMA-specific demo app (port 7861)
│
├── scripts/                # All training and evaluation scripts
│   ├── train_sft.py        # SFT training (Mistral + LLaMA)
│   ├── train_dpo.py        # DPO training (random negatives)
│   ├── train_dpo_hard.py   # DPO training (model-generated negatives)
│   ├── train_orpo.py       # ORPO training
│   ├── train_grpo.py       # GRPO training (v1 and v2)
│   ├── build_rag.py        # Build FAISS index from MedMCQA
│   ├── eval_sft.py         # Evaluation script (constrained decoding)
│   ├── eval_rag.py         # RAG evaluation with k-ablation
│   ├── eval_usmle.py       # USMLE generalisation evaluation
│   ├── error_analysis.py   # Error classification + calibration
│   ├── train_sft_seed.py   # Seed stability study training
│   └── augment_medmcqa.py  # Data augmentation script (future work)
│
├── data/                   # Dataset files
│   ├── medmcqa/            # MedMCQA train/val/test splits
│   └── usmle/              # MedQA-USMLE test samples (500)
│
├── models/                 # Base model weights (NOT in GitHub — too large)
│   ├── Mistral-7B-Instruct-v0.2/
│   └── LLaMA-3-8B-Instruct/ (or Meta-Llama-3-8B-Instruct)
│
├── results/                # All experimental results
│   ├── e0_baseline.txt     # Mistral baseline (43.1%)
│   ├── e1a_sft_10k.txt     # SFT 10k (49.7%)
│   ├── e1b_sft_30k.txt     # SFT 30k (51.8%)
│   ├── e2_sft_100k.txt     # SFT 100k (51.7%)
│   ├── e3a_dpo_rand.txt    # DPO random (50.8%)
│   ├── e3b_dpo_hard.txt    # DPO model-neg (36.6%)
│   ├── e3c_orpo_5k.txt     # ORPO 5k (52.3%)
│   ├── e3d_orpo_30k.txt    # ORPO 30k (49.8%)
│   ├── e3e_grpo_v1.txt     # GRPO v1 (43.9%)
│   ├── e3f_grpo_v2.txt     # GRPO v2 (51.5%)
│   ├── e4a_rag_30k.txt     # RAG 30k KB (53.6%)
│   ├── e4b_rag_182k_k1.txt # RAG 182k k=1 (57.3%)
│   ├── e4c_rag_182k_k3.txt # RAG 182k k=3 (57.8%) ← BEST
│   ├── e4e_rag_k5.txt      # RAG k=5 (57.1%)
│   ├── llama_results/      # All LLaMA experiment results
│   ├── usmle_eval.txt      # USMLE generalisation results
│   ├── dpo_usmle_eval.txt  # DPO on USMLE (54.0%)
│   ├── error_analysis.txt  # Error type classification
│   ├── calibration.txt     # Confidence calibration scores
│   ├── seed_study/         # 5-seed stability results
│   └── combined_index/     # FAISS index files (not in GitHub)
│
├── notebooks/              # Jupyter notebooks for exploration
│
├── logs/                   # Training logs
│
├── .gitignore              # Excludes models, large data, backups
└── README.md               # This file
```

---

## Quick Start

### Step 1 — Clone the repository

```bash
git clone https://github.com/AymanAsaad27/Open-Source-llm-tuning-for-MED-QA.git
cd Open-Source-llm-tuning-for-MED-QA
```

### Step 2 — Install dependencies

```bash
pip install torch==2.1.0 transformers peft trl bitsandbytes \
            sentence-transformers faiss-cpu gradio datasets \
            accelerate --break-system-packages
```

### Step 3 — Download base models (not in repo — too large for GitHub)

```bash
# Mistral
huggingface-cli download mistralai/Mistral-7B-Instruct-v0.2 \
    --local-dir models/Mistral-7B-Instruct-v0.2

# LLaMA (requires HuggingFace access approval from Meta)
huggingface-cli download meta-llama/Meta-Llama-3-8B-Instruct \
    --local-dir models/LLaMA-3-8B-Instruct
```

### Step 4 — Download datasets

```bash
# MedMCQA
python -c "from datasets import load_dataset; \
           load_dataset('openlifescienceai/medmcqa', cache_dir='data/medmcqa')"

# MedQA-USMLE
python -c "from datasets import load_dataset; \
           load_dataset('GBaker/MedQA-USMLE-4-options', cache_dir='data/usmle')"
```

---

## How to Run Each Experiment

### SFT Training

```bash
# Train on 30k samples (recommended starting point)
python scripts/train_sft.py \
    --model_path models/Mistral-7B-Instruct-v0.2 \
    --dataset_size 30000 \
    --output_dir results/sft_30k \
    --lora_r 8 --lora_alpha 16 --epochs 1 --seed 42
```

### DPO Training

```bash
# DPO with random negatives
python scripts/train_dpo.py \
    --model_path models/Mistral-7B-Instruct-v0.2 \
    --sft_adapter results/sft_30k \
    --num_pairs 5000 \
    --negative_type random

# DPO with model-generated hard negatives (produces 36.6% — see findings)
python scripts/train_dpo.py \
    --negative_type model_generated
```

### ORPO Training

```bash
python scripts/train_orpo.py \
    --model_path models/Mistral-7B-Instruct-v0.2 \
    --num_pairs 5000
```

### GRPO Training

```bash
# v1: from base model
python scripts/train_grpo.py --init base

# v2: from SFT checkpoint (recommended)
python scripts/train_grpo.py --init sft --sft_adapter results/sft_30k
```

### Build RAG Index

```bash
# Build FAISS index from full 182k MedMCQA knowledge base
python scripts/build_rag.py \
    --dataset_path data/medmcqa \
    --output_dir results/combined_index \
    --encoder_model all-MiniLM-L6-v2
# Runtime: ~45 minutes | Output: 281MB index
```

### RAG Evaluation

```bash
# Evaluate with k=3 (best configuration)
python scripts/eval_rag.py \
    --model_path models/Mistral-7B-Instruct-v0.2 \
    --sft_adapter results/sft_30k \
    --index_path results/combined_index \
    --k 3 \
    --num_samples 1000
```

### Evaluation (any experiment)

```bash
python scripts/eval_sft.py \
    --model_path models/Mistral-7B-Instruct-v0.2 \
    --adapter_path results/sft_30k \
    --num_samples 1000
```

---

## How to Run the Demo App

```bash
# Start Mistral demo on port 7860
python app_mistral.py

# Start LLaMA demo on port 7861
python app_llama.py

# Start combined app
python app.py
```

Open your browser at `http://localhost:7860`

The app shows:
- Side-by-side comparison: baseline vs fine-tuned model
- Confidence scores for each answer
- Retrieved RAG context (if RAG mode enabled)
- Auto-MCQ generation from any medical topic

---

## Hardware Requirements

| Component | Minimum | Used in This Thesis |
|---|---|---|
| GPU | RTX 3090 (24GB) | NVIDIA RTX 3090 24GB |
| RAM | 32GB | 64GB |
| Storage | 100GB free | 500GB SSD |
| CUDA | 11.8+ | CUDA 12.1 |
| Python | 3.9+ | Python 3.10 |

> All experiments were run on a **single RTX 3090**. No multi-GPU setup required.

---

## Key Hyperparameters

| Parameter | Value |
|---|---|
| LoRA rank (r) | 8 |
| LoRA alpha (α) | 16 |
| LoRA dropout | 0.05 |
| Target modules | q_proj, v_proj |
| Quantisation | 4-bit NF4 (bitsandbytes) |
| Learning rate (SFT) | 2e-4 |
| Learning rate (alignment) | 1e-5 |
| Batch size | 4 (effective 8 with grad accum) |
| Epochs | 1 |
| Max sequence length | 512 tokens |
| Optimiser | AdamW paged |
| LR scheduler | Cosine |
| Warmup ratio | 0.03 |
| Random seed | 42 |

---

## Complete Results

### Mistral-7B — MedMCQA (1,000 val samples)

| Experiment | Accuracy | Change |
|---|---|---|
| Baseline | 43.1% | — |
| SFT 10k | 49.7% | +6.6pp |
| SFT 30k | 51.8% | +8.7pp |
| SFT 100k | 51.7% | +8.6pp |
| DPO random | 50.8% | +7.7pp |
| DPO model-neg | 36.6% | −6.5pp ⚠ |
| ORPO 5k | 52.3% | +9.2pp |
| ORPO 30k | 49.8% | +6.7pp |
| GRPO v1 | 43.9% | +0.8pp |
| GRPO v2 | 51.5% | +8.4pp |
| RAG 30k KB | 53.6% | +10.5pp |
| RAG 182k k=1 | 57.3% | +14.2pp |
| **RAG 182k k=3** | **57.8%** | **+14.7pp ★** |
| RAG 182k k=5 | 57.1% | +14.0pp |

### LLaMA-3-8B — MedMCQA (1,000 val samples)

| Experiment | Accuracy | Change |
|---|---|---|
| Baseline | 56.0% | — |
| SFT 10k | 59.6% | +3.6pp |
| SFT 30k | 60.2% | +4.2pp |
| ORPO | 61.2% | +5.2pp |
| GRPO | 56.4% | +0.4pp |
| **RAG 182k k=3** | **62.6%** | **+6.6pp ★** |

### USMLE Generalisation (500 test samples)

| Config | Mistral | LLaMA |
|---|---|---|
| Baseline | 49.6% | 60.2% |
| SFT + MedMCQA RAG | 53.0% | 60.2% |
| SFT + USMLE RAG | 54.0% | 59.2% |
| DPO (no RAG) | 54.0% | — |

---

## Known Issues & Notes

**1. DPO hard negative result (36.6%)**
This is not a bug. This is a confirmed finding — model-generated hard negatives
are fundamentally incompatible with single-token MCQ preference optimisation.
The probability mass collapses because the gradient directions conflict.
See Section 5.3 of the thesis for full explanation.

**2. backup_today.tar.gz (1.4GB)**
This file is excluded from GitHub via .gitignore. It is a full server backup
and should not be committed.

**3. FAISS index not in GitHub**
results/combined_index/ is excluded because it is 281MB. Rebuild using:
`python scripts/build_rag.py`

**4. Base models not in GitHub**
Model weights are 14GB each. Download from HuggingFace (links above).

**5. LLaMA access**
LLaMA-3-8B requires accepting Meta's license on HuggingFace before downloading.
Visit: https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct

---

## Citation

If you use this code or findings, please cite:

```
Asaad, A. (2026). Fine-Tuning of Open-Source Large Language Models for
Enhanced Accuracy and Reliability in Medical Question Answering.
Undergraduate Thesis, Sichuan University.
```

---

## Contact

**Ayman Asaad**
GitHub: https://github.com/AymanAsaad27
HuggingFace: https://huggingface.co/AymanAsaad27
Email: shafiayman@gmail.com

---
## License

All source code in this repository is the intellectual property of
Sichuan University as work-for-hire output (职务工作产出).
Academic use with attribution is permitted.
Commercial use requires written permission from Sichuan University.
