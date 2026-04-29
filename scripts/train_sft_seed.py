"""
train_sft_seed.py
-----------------
Modified version of train_e2_qlora_30k.py that accepts a --seed argument
and saves to a seed-specific output directory.

Used for the seed stability study (10 runs with different seeds).

Usage:
    python scripts/train_sft_seed.py --seed 42
    python scripts/train_sft_seed.py --seed 123
    ... etc
"""

import json, os, torch, argparse
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, TrainingArguments, Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import random, numpy as np

# ─── ARGUMENT ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42, help="Random seed")
args = parser.parse_args()
SEED = args.seed

# ─── SET ALL SEEDS ────────────────────────────────────────────────────────────
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ─── PATHS ────────────────────────────────────────────────────────────────────
MODEL_PATH = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
TRAIN_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train_30k.jsonl"
VAL_FILE   = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
OUTPUT_DIR = f"/home/dk/Ayman/medical_qa_thesis/results/seed_study/seed_{SEED}"

MAX_LEN   = 512
VAL_LIMIT = 1000

print(f"{'='*55}")
print(f"  Seed stability run — SEED = {SEED}")
print(f"  Output: {OUTPUT_DIR}")
print(f"{'='*55}", flush=True)

# ─── LOAD DATA ────────────────────────────────────────────────────────────────
def load_jsonl(path, limit=None):
    data = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            data.append(json.loads(line))
    return data

print("Loading dataset...")
train_data = load_jsonl(TRAIN_FILE)
val_data   = load_jsonl(VAL_FILE, limit=VAL_LIMIT)
train_ds   = Dataset.from_list(train_data)
val_ds     = Dataset.from_list(val_data)
print(f"Train: {len(train_ds):,}  Val: {len(val_ds):,}")

# ─── TOKENIZER ────────────────────────────────────────────────────────────────
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ─── MODEL ────────────────────────────────────────────────────────────────────
print("Loading model (4-bit)...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, quantization_config=bnb_config, device_map="auto"
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)

# ─── LORA ─────────────────────────────────────────────────────────────────────
print("Applying LoRA...")
lora_config = LoraConfig(
    r=8, lora_alpha=16,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ─── TOKENISATION ─────────────────────────────────────────────────────────────
def tokenize_batch_masked(batch):
    prompts  = batch["prompt"]
    answers  = batch["answer"]
    full_texts   = [p + "\nAnswer: " + a for p, a in zip(prompts, answers)]
    prompt_texts = [p + "\nAnswer:"      for p in prompts]

    enc_full   = tokenizer(full_texts,   truncation=True, max_length=MAX_LEN, padding="max_length")
    enc_prompt = tokenizer(prompt_texts, truncation=True, max_length=MAX_LEN, padding="max_length")

    labels = []
    for full_ids, prompt_ids in zip(enc_full["input_ids"], enc_prompt["input_ids"]):
        lab = full_ids.copy()
        try:    prompt_len = prompt_ids.index(tokenizer.pad_token_id)
        except: prompt_len = len(prompt_ids)
        for i in range(prompt_len):
            lab[i] = -100
        labels.append(lab)

    enc_full["labels"] = labels
    return enc_full

print("Tokenizing...")
train_tok = train_ds.map(tokenize_batch_masked, batched=True, batch_size=8)
val_tok   = val_ds.map(tokenize_batch_masked,   batched=True, batch_size=8)
cols = ["input_ids", "attention_mask", "labels"]
train_tok.set_format(type="torch", columns=cols)
val_tok.set_format(  type="torch", columns=cols)

# ─── TRAINING ─────────────────────────────────────────────────────────────────
print("Starting training...")
training_args = TrainingArguments(
    output_dir                  = OUTPUT_DIR,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 8,
    num_train_epochs            = 1,
    learning_rate               = 1e-4,
    logging_steps               = 50,
    save_steps                  = 500,
    save_total_limit            = 1,      # save only 1 checkpoint to save disk
    fp16                        = True,
    report_to                   = [],
    seed                        = SEED,   # pass seed to TrainingArguments too
    data_seed                   = SEED,
)

trainer = Trainer(
    model        = model,
    args         = training_args,
    train_dataset= train_tok,
)
trainer.train()

# ─── SAVE ─────────────────────────────────────────────────────────────────────
print("Saving adapter...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
print(f"Saved to: {OUTPUT_DIR}", flush=True)
