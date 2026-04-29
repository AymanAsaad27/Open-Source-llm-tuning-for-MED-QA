from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch
import json

BASE_MODEL_PATH = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH = "/home/dk/Ayman/medical_qa_thesis/results/orpo_5k/lora_adapter"
VAL_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
N_EVAL = 1000

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def extract_choice_simple(text):
    text = text.strip().upper()
    for ch in ["A", "B", "C", "D"]:
        if text == ch:
            return ch
    for ch in ["A", "B", "C", "D"]:
        if text.startswith(ch):
            return ch
    for ch in ["A", "B", "C", "D"]:
        if ch in text[:10]:
            return ch
    return None

@torch.no_grad()
def eval_mcq(model, tokenizer, val_data, n=1000):
    correct = 0
    total = min(n, len(val_data))

    for i in range(total):
        ex = val_data[i]
        prompt = ex["prompt"] + "\nAnswer:"
        gold = ex["answer"].strip()

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

        pred_raw = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        pred = extract_choice_simple(pred_raw)

        if pred == gold:
            correct += 1

        if i % 100 == 0:
            print(f"Processed {i}/{total}")

    return {
        "n": total,
        "correct": correct,
        "accuracy": correct / total
    }

print("Loading validation data...")
val_data = load_jsonl(VAL_FILE)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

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

print("Loading ORPO adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

print("Running ORPO evaluation...")
result = eval_mcq(model, tokenizer, val_data, n=N_EVAL)

print("\n===== ORPO RESULT =====")
print(result)
