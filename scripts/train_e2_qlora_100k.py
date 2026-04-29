import os
import json
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

BASE_MODEL_PATH = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
TRAIN_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train_100k.jsonl"
OUTPUT_DIR = "/home/dk/Ayman/medical_qa_thesis/results/e2_mistral7b_qlora_100k"

MAX_LENGTH = 512

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

print("Torch CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Loading train data...")
train_data = load_jsonl(TRAIN_FILE)
print("Train size:", len(train_data))

train_ds = Dataset.from_list(train_data)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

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
    torch_dtype=torch.float16,
    device_map="auto",
)

model = prepare_model_for_kbit_training(model)

print("Applying LoRA...")
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

def tokenize_function(example):
    text = example["prompt"] + "\nAnswer: " + example["answer"]
    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )

    prompt_only = example["prompt"] + "\nAnswer:"
    prompt_ids = tokenizer(
        prompt_only,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
    )["input_ids"]

    labels = tokenized["input_ids"].copy()

    prompt_len = 0
    for tid in prompt_ids:
        if tid == tokenizer.pad_token_id:
            break
        prompt_len += 1

    for i in range(prompt_len):
        labels[i] = -100

    tokenized["labels"] = labels
    return tokenized

print("Tokenizing dataset...")
train_ds = train_ds.map(tokenize_function, remove_columns=train_ds.column_names)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=2e-4,
    num_train_epochs=1,
    logging_steps=50,
    save_steps=1000,
    save_total_limit=2,
    fp16=True,
    bf16=False,
    report_to="none",
    remove_unused_columns=False,
)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    data_collator=data_collator,
)

print("Starting training...")
trainer.train()

print("Saving adapter...")
adapter_dir = os.path.join(OUTPUT_DIR, "lora_adapter")
os.makedirs(adapter_dir, exist_ok=True)
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))

print("Done. Saved to:", OUTPUT_DIR)
