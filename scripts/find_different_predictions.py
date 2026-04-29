import json
import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from peft import PeftModel

BASE_MODEL  = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
SFT_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
VAL_FILE    = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"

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

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

print("Loading BASE model...")
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
base_model.eval()

print("Loading FINE-TUNED model...")
ft_base  = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
ft_model = PeftModel.from_pretrained(ft_base, SFT_ADAPTER)
ft_model.eval()

allowed_ids      = get_allowed_ids(tokenizer)
logits_processor = LogitsProcessorList([OnlyABCDProcessor(allowed_ids)])

def predict(model, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            logits_processor=logits_processor,
            pad_token_id=tokenizer.eos_token_id,
        )
    decoded  = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return extract_choice(decoded[len(prompt):])

print("Loading validation data...")
data = []
with open(VAL_FILE) as f:
    for line in f:
        line = line.strip()
        if line:
            data.append(json.loads(line))

ft_wins    = []
base_wins  = []

print("Searching for contrasting examples...")
for i, item in enumerate(data[:1000]):
    prompt = item["prompt"] + "\nAnswer:"
    gold   = item["answer"]

    base_pred = predict(base_model, prompt)
    ft_pred   = predict(ft_model,   prompt)

    if base_pred != ft_pred:
        entry = {
            "prompt":    item["prompt"],
            "gold":      gold,
            "base_pred": base_pred,
            "ft_pred":   ft_pred,
        }
        if ft_pred == gold and base_pred != gold:
            ft_wins.append(entry)
            print(f"\nFT WIN found at sample {i}!")
            print(f"Question: {item['prompt'][:100]}...")
            print(f"Gold: {gold} | Base: {base_pred} | FT: {ft_pred}")
        elif base_pred == gold and ft_pred != gold:
            base_wins.append(entry)

    if i % 100 == 0:
        print(f"Processed {i}/1000 | FT wins: {len(ft_wins)} | Base wins: {len(base_wins)}")

    if len(ft_wins) >= 10:
        break

print(f"\nTotal FT wins: {len(ft_wins)}")
print(f"Total Base wins: {len(base_wins)}")

# Save for use in app
output = {"ft_wins": ft_wins, "base_wins": base_wins}
with open("/home/dk/Ayman/medical_qa_thesis/data/contrast_examples.json", "w") as f:
    json.dump(output, f, indent=2)

print("\nTop FT win examples:")
for ex in ft_wins[:5]:
    print(f"\nQ: {ex['prompt'][:120]}...")
    print(f"Gold: {ex['gold']} | Base WRONG: {ex['base_pred']} | FT CORRECT: {ex['ft_pred']}")
