import os
import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from trl import DPOTrainer, DPOConfig

BASE_MODEL_PATH = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
SFT_ADAPTER_PATH = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
DPO_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_dpo_5k.jsonl"
OUTPUT_DIR = "/home/dk/Ayman/medical_qa_thesis/results/e3_mistral7b_dpo_5k"


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


print("Loading DPO dataset...")
train_data = load_jsonl(DPO_FILE)
train_ds = Dataset.from_list(train_data)
print("Train size:", len(train_ds))

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# TRL docs note the processing class padding side should be left
tokenizer.padding_side = "left"

print("Loading base model in 4-bit...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
)

print("Loading SFT adapter (E2 checkpoint)...")
model = PeftModel.from_pretrained(
    base_model,
    SFT_ADAPTER_PATH,
    is_trainable=True,
)

model.config.use_cache = False

print("Building DPOConfig...")
training_args = DPOConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=5e-5,
    num_train_epochs=1,
    logging_steps=20,
    save_steps=200,
    save_total_limit=2,
    fp16=True,
    report_to="none",
    beta=0.1,
    max_length=512,
    remove_unused_columns=False,
)

print("Building DPOTrainer...")
trainer = DPOTrainer(
    model=model,
    ref_model=None,
    args=training_args,
    train_dataset=train_ds,
    processing_class=tokenizer,
)

print("Starting DPO training...")
trainer.train()

print("Saving DPO adapter...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))

print("Done. Saved to:", OUTPUT_DIR)
