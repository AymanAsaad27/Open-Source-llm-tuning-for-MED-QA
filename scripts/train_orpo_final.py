import os
import json
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, prepare_model_for_kbit_training
from trl import ORPOTrainer, ORPOConfig

BASE_MODEL  = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
SFT_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
DATA_FILE   = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_model_negatives.jsonl"
OUTPUT_DIR  = "/home/dk/Ayman/medical_qa_thesis/results/orpo_final"

print("Loading dataset...")
data = []
with open(DATA_FILE, "r") as f:
    for line in f:
        line = line.strip()
        if line:
            obj = json.loads(line)
            chosen_letter   = obj["chosen"].strip()
            rejected_letter = obj["rejected"].strip()
            obj["chosen"]   = f" The correct answer is {chosen_letter}."
            obj["rejected"] = f" The correct answer is {rejected_letter}."
            data.append(obj)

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
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb,
    device_map="auto",
)
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)

print("Loading SFT adapter...")
model = PeftModel.from_pretrained(model, SFT_ADAPTER, is_trainable=True)
model.config.use_cache = False
print("Model loaded!")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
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
    learning_rate=5e-6,
    num_train_epochs=2,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    report_to=[],
    max_length=512,
    max_prompt_length=384,
    remove_unused_columns=False,
    fp16=True,
    max_grad_norm=0.5,
    beta=0.1,
)

print("Building ORPO trainer...")
trainer = ORPOTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
    peft_config=lora_config,
)

print("Starting final ORPO training...")
trainer.train()

print("Saving adapter...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
print("Done. Saved to:", OUTPUT_DIR)
