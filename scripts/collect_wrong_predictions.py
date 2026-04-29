import json
import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from peft import PeftModel

BASE_MODEL   = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
SFT_ADAPTER  = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
TRAIN_FILE   = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train.jsonl"
OUTPUT_FILE  = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_model_negatives.jsonl"
N_SAMPLES    = 50000  # check 50k, collect wrong ones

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
    if text is None:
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

print("Loading base model in 4-bit...")
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")

print("Loading SFT adapter...")
model = PeftModel.from_pretrained(model, SFT_ADAPTER)
model.eval()

allowed_ids = get_allowed_ids(tokenizer)
processor = LogitsProcessorList([OnlyABCDProcessor(allowed_ids)])

print("Loading training data...")
data = []
with open(TRAIN_FILE, "r") as f:
    for line in f:
        line = line.strip()
        if line:
            data.append(json.loads(line))
data = data[:N_SAMPLES]
print(f"Checking {len(data)} samples...")

wrong_pairs = []
skipped = 0

for i, item in enumerate(data):
    try:
        prompt = item["prompt"] + "\nAnswer:"
        gold   = item["answer"]

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                logits_processor=processor
            )

        decoded  = tokenizer.decode(out[0], skip_special_tokens=True)
        pred_raw = decoded[len(prompt):].strip()
        pred     = extract_choice(pred_raw)

        # Only collect wrong predictions
        if pred is not None and pred != gold:
            wrong_pairs.append({
                "prompt":   prompt,
                "chosen":   " " + gold,
                "rejected": " " + pred
            })

        if i % 500 == 0:
            print(f"Processed {i}/{len(data)} | Wrong pairs collected: {len(wrong_pairs)}")

        # Stop if we have enough
        if len(wrong_pairs) >= 20000:
            print("Collected 20k wrong pairs, stopping early.")
            break

    except Exception as e:
        skipped += 1
        continue

print(f"\nTotal wrong pairs collected: {len(wrong_pairs)}")
print(f"Skipped: {skipped}")

with open(OUTPUT_FILE, "w") as f:
    for pair in wrong_pairs:
        f.write(json.dumps(pair) + "\n")

print(f"Saved to {OUTPUT_FILE}")
