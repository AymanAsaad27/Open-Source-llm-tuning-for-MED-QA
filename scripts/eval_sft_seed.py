"""
eval_sft_seed.py
----------------
Evaluates a single seed adapter on MedMCQA validation set (1000 samples).
Appends the accuracy result to results/seed_study/seed_results.txt.

Usage:
    python scripts/eval_sft_seed.py --seed 42
"""

import json, os, re, torch, argparse

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()
SEED = args.seed

from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, LogitsProcessor, LogitsProcessorList
)
from peft import PeftModel

MODEL_PATH   = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH = f"/home/dk/Ayman/medical_qa_thesis/results/seed_study/seed_{SEED}/lora_adapter"
VAL_FILE     = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
RESULTS_FILE = "/home/dk/Ayman/medical_qa_thesis/results/seed_study/seed_results.txt"
N_EVAL       = 1000
VALID        = {"A","B","C","D"}

class OnlyABCDProcessor(LogitsProcessor):
    def __init__(self, ids): self.ids = set(ids)
    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        mask[:, list(self.ids)] = 0
        return scores + mask

def get_allowed_ids(tok):
    allowed = set()
    for c in ["A","B","C","D"," A"," B"," C"," D","\nA","\nB","\nC","\nD"]:
        ids = tok.encode(c, add_special_tokens=False)
        if len(ids) == 1: allowed.add(ids[0])
    return sorted(list(allowed))

def extract_choice(text):
    if not text: return None
    t = text.strip().upper()
    if t in VALID: return t
    m = re.search(r'\b([ABCD])\b', t)
    return m.group(1) if m else None

def load_jsonl(path, limit=None):
    data = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit: break
            data.append(json.loads(line))
    return data

print(f"Evaluating seed {SEED} adapter on MedMCQA val (n={N_EVAL})...", flush=True)

val_data = load_jsonl(VAL_FILE, limit=N_EVAL)

bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True
)
tok = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
if tok.pad_token is None: tok.pad_token = tok.eos_token
proc = LogitsProcessorList([OnlyABCDProcessor(get_allowed_ids(tok))])

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()

correct = 0
for i, item in enumerate(val_data):
    prompt = item["prompt"]
    gold   = item["answer"]
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                             logits_processor=proc, pad_token_id=tok.eos_token_id)
    pred = extract_choice(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    if pred == gold: correct += 1
    if i % 100 == 0:
        print(f"  [{i}/{N_EVAL}] running acc: {correct/(i+1)*100:.1f}%", flush=True)

acc = correct / N_EVAL
print(f"\n  Seed {SEED} FINAL: {correct}/{N_EVAL} = {acc:.4f} ({acc*100:.2f}%)", flush=True)

# Append to results file
os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
with open(RESULTS_FILE, "a") as f:
    f.write(f"seed_{SEED:>5}  {acc:.4f}  ({acc*100:.2f}%)\n")
print(f"Appended to {RESULTS_FILE}")
