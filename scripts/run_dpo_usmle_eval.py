"""
run_dpo_usmle_eval.py  (v2 - mirror fix)
-----------------------------------------
Evaluates the DPO (random negatives) adapter on MedQA-USMLE.
Uses hf-mirror.com since huggingface.co is blocked on this server.

Run:
    cd /home/dk/Ayman/medical_qa_thesis
    conda activate medqa
    nohup python scripts/run_dpo_usmle_eval.py > results/dpo_usmle_log.txt 2>&1 &
    tail -f results/dpo_usmle_log.txt
"""

import os, re, torch

# ── CRITICAL: set mirror BEFORE importing datasets ────────────────────────────
os.environ["HF_ENDPOINT"]         = "https://hf-mirror.com"
os.environ["HUGGINGFACE_HUB_URL"] = "https://hf-mirror.com"
# ─────────────────────────────────────────────────────────────────────────────

from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, LogitsProcessor, LogitsProcessorList
)
from peft import PeftModel

# ─── PATHS ────────────────────────────────────────────────────────────────────
MISTRAL_MODEL   = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
MISTRAL_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/e3_mistral7b_dpo_5k/lora_adapter"
OUTPUT_FILE     = "/home/dk/Ayman/medical_qa_thesis/results/dpo_usmle_eval.txt"
N_EVAL          = 500
VALID           = {"A", "B", "C", "D"}

# ─── CONSTRAINED DECODING ─────────────────────────────────────────────────────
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
        if len(ids) == 1:
            allowed.add(ids[0])
    return sorted(list(allowed))

def extract_choice(text):
    if not text: return None
    t = text.strip().upper()
    if t in VALID: return t
    import re
    m = re.search(r'\b([ABCD])\b', t)
    return m.group(1) if m else None

def make_prompt(item):
    q        = item["question"]
    opts     = item["options"]
    opt_text = "\n".join([f"{k}) {v}" for k, v in opts.items()])
    return (f"You are a medical expert.\n\nQuestion:\n{q}\n\n"
            f"Options:\n{opt_text}\n\nAnswer with only A, B, C, or D.\nAnswer:")

# ─── EVALUATE ─────────────────────────────────────────────────────────────────
def evaluate(model, tokenizer, processor, data, label=""):
    correct = 0
    total   = min(N_EVAL, len(data))
    for i in range(total):
        item   = data[i]
        gold   = item["answer_idx"]
        prompt = make_prompt(item)
        inputs = tokenizer(
            prompt, return_tensors="pt",
            truncation=True, max_length=1024
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                logits_processor=processor,
                pad_token_id=tokenizer.eos_token_id
            )
        pred = extract_choice(
            tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )
        )
        if pred == gold:
            correct += 1
        if i % 50 == 0:
            print(f"  [{label}] {i}/{total} | Running acc: "
                  f"{correct/(i+1)*100:.1f}%", flush=True)

    acc = correct / total
    print(f"\n  [{label}] FINAL: {correct}/{total} = "
          f"{acc:.4f} ({acc*100:.1f}%)", flush=True)
    return acc

# ─── MAIN ─────────────────────────────────────────────────────────────────────
print("=" * 60)
print("DPO Generalisation — MedQA-USMLE Evaluation")
print(f"Adapter : {MISTRAL_ADAPTER}")
print(f"Samples : {N_EVAL}")
print("=" * 60, flush=True)

# Load dataset via mirror
print("\nLoading MedQA-USMLE (hf-mirror.com) ...")
try:
    ds   = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
    data = list(ds)[:N_EVAL]
    print(f"OK — loaded {len(data)} samples.")
except Exception as e:
    print(f"Mirror failed: {e}")
    print("Trying local cache ...")
    ds   = load_dataset("GBaker/MedQA-USMLE-4-options",
                        split="test", local_files_only=True)
    data = list(ds)[:N_EVAL]
    print(f"OK — loaded {len(data)} samples from cache.")

# Load model
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

print(f"\nLoading tokenizer ...")
tok = AutoTokenizer.from_pretrained(MISTRAL_MODEL, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
proc = LogitsProcessorList([OnlyABCDProcessor(get_allowed_ids(tok))])

print("Loading Mistral-7B base model (4-bit) ...")
model = AutoModelForCausalLM.from_pretrained(
    MISTRAL_MODEL, quantization_config=bnb, device_map="auto"
)
model.eval()

# Step 1: baseline
print("\n--- Step 1: Baseline (no adapter) ---", flush=True)
acc_base = evaluate(model, tok, proc, data, label="Baseline")

# Step 2: DPO
print(f"\n--- Step 2: Loading DPO adapter ---", flush=True)
model_dpo = PeftModel.from_pretrained(model, MISTRAL_ADAPTER)
model_dpo.eval()
print("--- Evaluating DPO model ---", flush=True)
acc_dpo = evaluate(model_dpo, tok, proc, data, label="DPO")

# Results
improvement = (acc_dpo - acc_base) * 100
print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)
print(f"  Baseline USMLE   : {acc_base*100:.1f}%  (expected ~49.6%)")
print(f"  DPO USMLE        : {acc_dpo*100:.1f}%")
print(f"  Improvement      : {improvement:+.1f} pp")
print(f"  DPO MedMCQA      : 50.8%  (in-domain reference)")
print("=" * 60)

if improvement >= 1.0:
    verdict = "GENERALISES: DPO transfers to out-of-domain USMLE"
elif improvement >= 0:
    verdict = "MARGINAL: slight transfer, limited generalisation"
else:
    verdict = "DOES NOT GENERALISE: DPO overfits MedMCQA distribution"
print(f"  Verdict: {verdict}\n")

with open(OUTPUT_FILE, "w") as f:
    f.write("DPO Generalisation Evaluation — MedQA-USMLE\n")
    f.write("=" * 50 + "\n")
    f.write(f"Adapter             : {MISTRAL_ADAPTER}\n")
    f.write(f"N samples           : {N_EVAL}\n")
    f.write("-" * 50 + "\n")
    f.write(f"Mistral Baseline    : {acc_base:.4f} ({acc_base*100:.1f}%)\n")
    f.write(f"Mistral DPO (USMLE) : {acc_dpo:.4f} ({acc_dpo*100:.1f}%)\n")
    f.write(f"Improvement         : {improvement:+.1f} pp\n")
    f.write(f"DPO MedMCQA acc     : 50.8% (in-domain)\n")
    f.write(f"Verdict             : {verdict}\n")

print(f"Saved to: {OUTPUT_FILE}")
