import os
import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

BASE_MODEL   = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
SFT_ADAPTER  = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
DATA_FILE    = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_model_negatives.jsonl"
OUTPUT_DIR   = "/home/dk/Ayman/medical_qa_thesis/results/dpo_negatives_v2"

print("Loading dataset...")
data = []
with open(DATA_FILE, "r") as f:
    for line in f:
        line = line.strip()
        if line:
            data.append(json.loads(line))
print(f"Train size: {len(data)}")
dataset = Dataset.from_list(data)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

print("Loading base model in 4-bit...")
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)

print("Loading SFT adapter...")
model = PeftModel.from_pretrained(model, SFT_ADAPTER, is_trainable=True)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

config = DPOConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,   # much lower than before
    fp16=True,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    beta=0.5,             # higher beta = more conservative, preserves SFT
    max_length=512,
    max_prompt_length=256,
    remove_unused_columns=False,
    report_to=[],
)

print("Starting DPO v2 training...")
trainer = DPOTrainer(
    model=model,
    args=config,
    train_dataset=dataset,
    tokenizer=tokenizer,
    peft_config=lora_config,
)
trainer.train()

print("Saving adapter...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
print("Done. Saved to:", OUTPUT_DIR)
