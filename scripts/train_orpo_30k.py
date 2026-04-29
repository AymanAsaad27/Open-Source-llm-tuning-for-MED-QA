import os
import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, prepare_model_for_kbit_training
from trl import ORPOTrainer, ORPOConfig

BASE_MODEL_PATH  = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
SFT_ADAPTER_PATH = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
PREF_FILE        = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_orpo_30k.jsonl"
OUTPUT_DIR       = "/home/dk/Ayman/medical_qa_thesis/results/orpo_30k"

print("Loading dataset...")
data = []
with open(PREF_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            data.append(json.loads(line))
print(f"Train size: {len(data)}")
train_ds = Dataset.from_list(data)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

print("Loading base model in 4-bit...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)

print("Loading SFT adapter...")
model = PeftModel.from_pretrained(model, SFT_ADAPTER_PATH, is_trainable=True)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

print("Building ORPO config...")
training_args = ORPOConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=1e-5,
    num_train_epochs=1,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    report_to=[],
    max_length=512,
    max_prompt_length=256,
    remove_unused_columns=False,
    fp16=True,
    max_grad_norm=1.0,
    beta=0.1,
)

print("Building ORPO trainer...")
trainer = ORPOTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    tokenizer=tokenizer,
    peft_config=lora_config,
)

print("Starting ORPO training...")
trainer.train()

print("Saving ORPO adapter...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
print("Done. Saved to:", OUTPUT_DIR)
