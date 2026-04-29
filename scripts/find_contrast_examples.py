import json
import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from peft import PeftModel

BASE_MODEL  = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
SFT_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
VAL_FILE    = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
OUTPUT_FILE = "/home/dk/Ayman/medical_qa_thesis/data/contrast_examples.json"

VALID = {"A", "B", "C", "D"}

class OnlyABCDProcessor(LogitsProcessor):
    def __init__(self, allowed_token_ids):
        self.allowed_token_ids = set(allowed_token_ids)
    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        mask[:, list(self.allowed_token_ids)] = 0
        return scores + mask

def get_allowed_ids(tokenizer):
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

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading base model...")
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
base_model.eval()

print("Loading fine-tuned model...")
ft_model = PeftModel.from_pretrained(base_model, SFT_ADAPTER)
ft_model.eval()

allowed_ids = get_allowed_ids(tokenizer)
processor   = LogitsProcessorList([OnlyABCDProcessor(allowed_ids)])

def predict(model, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            logits_processor=processor,
            pad_token_id=tokenizer.eos_token_id,
        )
    decoded  = tokenizer.decode(outputs[0], skip_special_tokens=True)
    pred_raw = decoded[len(prompt):].strip().upper()
    return extract_choice(pred_raw)

print("Loading validation data...")
data = []
with open(VAL_FILE, "r") as f:
    for line in f:
        line = line.strip()
        if line:
            data.append(json.loads(line))

# Check first 500 samples
data = data[:500]

ft_wins    = []  # base wrong, ft correct
both_wrong = []  # both wrong
both_right = []  # both correct

print("Comparing models on validation data...")
for i, item in enumerate(data):
    prompt = item["prompt"] + "\nAnswer:"
    gold   = item["answer"]

    base_pred = predict(base_model, prompt)
    ft_pred   = predict(ft_model, prompt)

    entry = {
        "prompt":    item["prompt"],
        "answer":    gold,
        "base_pred": base_pred,
        "ft_pred":   ft_pred,
    }

    if base_pred != gold and ft_pred == gold:
        ft_wins.append(entry)
    elif base_pred != gold and ft_pred != gold:
        both_wrong.append(entry)
    elif base_pred == gold and ft_pred == gold:
        both_right.append(entry)

    if i % 50 == 0:
        print(f"Processed {i}/500 | FT wins: {len(ft_wins)} | Both right: {len(both_right)} | Both wrong: {len(both_wrong)}")

    if len(ft_wins) >= 20:
        print("Found 20 contrast examples, stopping.")
        break

print(f"\nResults:")
print(f"Fine-tune wins (base wrong, ft correct): {len(ft_wins)}")
print(f"Both correct: {len(both_right)}")
print(f"Both wrong:   {len(both_wrong)}")

results = {
    "ft_wins":    ft_wins[:20],
    "both_right": both_right[:5],
    "both_wrong": both_wrong[:5],
}

with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=2)

print(f"Saved to {OUTPUT_FILE}")
