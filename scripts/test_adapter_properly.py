import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL  = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
SFT_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
VAL_FILE    = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"

VALID = {"A", "B", "C", "D"}

def get_allowed_ids(tokenizer):
    from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
    candidates = ["A","B","C","D"," A"," B"," C"," D","\nA","\nB","\nC","\nD"]
    allowed = set()
    for c in candidates:
        ids = tokenizer.encode(c, add_special_tokens=False)
        if len(ids) == 1:
            allowed.add(ids[0])
    return sorted(list(allowed))

def extract_choice(text):
    if not text:
        return None
    t = text.strip().upper()
    if t in VALID:
        return t
    m = re.search(r'\b([ABCD])\b', t)
    return m.group(1) if m else None

import json
data = []
with open(VAL_FILE) as f:
    for line in f:
        line = line.strip()
        if line:
            data.append(json.loads(line))

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# ---- Test BASE model separately ----
print("Loading BASE model...")
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
base_model.eval()

base_correct = 0
for i, item in enumerate(data[:200]):
    prompt = item["prompt"] + "\nAnswer:"
    gold   = item["answer"]
    inputs = tokenizer(prompt, return_tensors="pt").to(base_model.device)
    with torch.no_grad():
        out = base_model.generate(**inputs, max_new_tokens=1,
              do_sample=False, pad_token_id=tokenizer.eos_token_id)
    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    pred    = extract_choice(decoded[len(prompt):])
    if pred == gold:
        base_correct += 1

print(f"BASE model accuracy: {base_correct}/200 = {base_correct/200:.3f}")

# ---- Test FINE-TUNED model separately ----
print("Loading FINE-TUNED model...")
ft_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
ft_model = PeftModel.from_pretrained(ft_base, SFT_ADAPTER)
ft_model.eval()

ft_correct = 0
for i, item in enumerate(data[:200]):
    prompt = item["prompt"] + "\nAnswer:"
    gold   = item["answer"]
    inputs = tokenizer(prompt, return_tensors="pt").to(ft_model.device)
    with torch.no_grad():
        out = ft_model.generate(**inputs, max_new_tokens=1,
              do_sample=False, pad_token_id=tokenizer.eos_token_id)
    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    pred    = extract_choice(decoded[len(prompt):])
    if pred == gold:
        ft_correct += 1

print(f"FINE-TUNED model accuracy: {ft_correct}/200 = {ft_correct/200:.3f}")
print(f"Improvement: {(ft_correct - base_correct)/200:.3f}")
