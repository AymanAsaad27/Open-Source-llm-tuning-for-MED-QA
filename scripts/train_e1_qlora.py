import json
import os
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_PATH = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
TRAIN_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train_10k.jsonl"
VAL_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
OUTPUT_DIR = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_10k"

MAX_LEN = 512
VAL_LIMIT = 1000


def load_jsonl(path, limit=None):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            data.append(json.loads(line))
    return data


print("Loading dataset...")
train_data = load_jsonl(TRAIN_FILE)
val_data = load_jsonl(VAL_FILE, limit=VAL_LIMIT)

train_ds = Dataset.from_list(train_data)
val_ds = Dataset.from_list(val_data)

print("Train size:", len(train_ds))
print("Val size:", len(val_ds))

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print("Loading model in 4-bit...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
)

model.config.use_cache = False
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


def tokenize_batch_masked(batch):
    prompts = batch["prompt"]
    answers = batch["answer"]

    full_texts = []
    prompt_texts = []

    for p, a in zip(prompts, answers):
        prompt_part = p + "\nAnswer:"
        full_part = p + "\nAnswer: " + a
        prompt_texts.append(prompt_part)
        full_texts.append(full_part)

    enc_full = tokenizer(
        full_texts,
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length",
    )

    enc_prompt = tokenizer(
        prompt_texts,
        truncation=True,
        max_length=MAX_LEN,
        padding="max_length",
    )

    labels = []
    for full_ids, prompt_ids in zip(enc_full["input_ids"], enc_prompt["input_ids"]):
        lab = full_ids.copy()

        try:
            prompt_len = prompt_ids.index(tokenizer.pad_token_id)
        except ValueError:
            prompt_len = len(prompt_ids)

        for i in range(prompt_len):
            lab[i] = -100

        labels.append(lab)

    enc_full["labels"] = labels
    return enc_full


print("Tokenizing datasets...")
train_tok = train_ds.map(tokenize_batch_masked, batched=True, batch_size=8)
val_tok = val_ds.map(tokenize_batch_masked, batched=True, batch_size=8)

cols = ["input_ids", "attention_mask", "labels"]
train_tok.set_format(type="torch", columns=cols)
val_tok.set_format(type="torch", columns=cols)

print("Preparing training...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    learning_rate=1e-4,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    fp16=True,
    report_to=[],
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
)

print("Starting training...")
trainer.train()

print("Saving model...")
os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))

print("Done. Saved to:", OUTPUT_DIR)
