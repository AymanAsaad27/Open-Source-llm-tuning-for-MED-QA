import json, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from peft import PeftModel

LLAMA_MODEL = "/home/dk/Ayman/medical_qa_thesis/models/modelscope/Meta-Llama-3-8B-Instruct"
SFT_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/llama_l2_sft_30k/lora_adapter"
VAL_FILE    = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
VALID       = {"A","B","C","D"}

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
        if len(ids)==1: allowed.add(ids[0])
    return sorted(list(allowed))

def extract_choice(text):
    if not text: return None
    t = text.strip().upper()
    if t in VALID: return t
    m = re.search(r'\b([ABCD])\b', t)
    return m.group(1) if m else None

tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)

print("Loading LLaMA base...")
base = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL, quantization_config=bnb, device_map="auto")
base.eval()

print("Loading LLaMA FT...")
ft_b = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL, quantization_config=bnb, device_map="auto")
ft   = PeftModel.from_pretrained(ft_b, SFT_ADAPTER)
ft.eval()

allowed_ids = get_allowed_ids(tokenizer)
processor   = LogitsProcessorList([OnlyABCDProcessor(allowed_ids)])

def predict(model, prompt):
    inputs = tokenizer(prompt, return_tensors="pt",
                      truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                             logits_processor=processor,
                             pad_token_id=tokenizer.eos_token_id)
    return extract_choice(tokenizer.decode(
        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))

val_data = []
with open(VAL_FILE) as f:
    for line in f:
        line = line.strip()
        if line: val_data.append(json.loads(line))

ft_wins    = []
both_right = []

print("Scanning all 4183 validation samples...")
for i, item in enumerate(val_data):
    prompt    = item["prompt"] + "\nAnswer:"
    gold      = item["answer"]
    base_pred = predict(base, prompt)
    ft_pred   = predict(ft, prompt)

    if base_pred != gold and ft_pred == gold:
        ft_wins.append(item)
    elif base_pred == gold and ft_pred == gold:
        both_right.append(item)

    if i % 200 == 0:
        print(f"Processed {i}/{len(val_data)} | FT wins: {len(ft_wins)} | Both right: {len(both_right)}")

    if len(ft_wins) >= 15:
        print("Found enough examples!")
        break

print(f"\nTotal FT wins: {len(ft_wins)}")
print(f"Total both right: {len(both_right)}")

print("\n=== TOP FT WIN EXAMPLES ===")
for i, ex in enumerate(ft_wins[:10]):
    print(f"\n[{i}] Prompt: {ex['prompt'][:300]}")
    print(f"Gold: {ex['answer']}")

import json
with open("/home/dk/Ayman/medical_qa_thesis/data/llama_contrast_v2.json","w") as f:
    json.dump({"ft_wins": ft_wins[:10], "both_right": both_right[:5]}, f, indent=2)
print("\nSaved to llama_contrast_v2.json")
