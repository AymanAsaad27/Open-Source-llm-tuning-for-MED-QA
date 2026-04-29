from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch
import json

BASE_MODEL_PATH = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
VAL_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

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

print("Loading E2 adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

for i in range(5):
    ex = val_data[i]
    prompt = ex["prompt"] + "\nAnswer:"
    gold = ex["answer"].strip()

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            num_return_sequences=4,
            pad_token_id=tokenizer.eos_token_id,
        )

    print("=" * 80)
    print("INDEX:", i, "GOLD:", gold)
    for j, out in enumerate(outputs):
        new_text = tokenizer.decode(out[inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        print(f"CANDIDATE {j+1}: {repr(new_text)}")
