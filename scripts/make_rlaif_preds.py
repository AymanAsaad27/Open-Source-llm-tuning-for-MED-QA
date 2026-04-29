import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_PATH = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"

INPUT_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train_30k.jsonl"
OUTPUT_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_rlaif_preds_5k.jsonl"
N = 5000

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
        if f"ANSWER: {ch}" in text:
            return ch
        if text.startswith(ch):
            return ch
    for ch in ["A", "B", "C", "D"]:
        if ch in text[:10]:
            return ch
    return None

print("Loading data...")
data = load_jsonl(INPUT_FILE)[:N]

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

print("Loading E2 adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

print("Generating predictions...")
with open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
    for i, ex in enumerate(data):
        prompt = ex["prompt"] + "\nAnswer:"
        gold = ex["answer"].strip()

        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)

        with torch.no_grad():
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

        out = {
            "prompt": prompt,
            "gold": gold,
            "pred": pred,
            "pred_raw": pred_raw
        }
        fout.write(json.dumps(out, ensure_ascii=False) + "\n")

        if i % 100 == 0:
            print(f"Processed {i}/{N}")

print("Saved predictions to:", OUTPUT_FILE)
