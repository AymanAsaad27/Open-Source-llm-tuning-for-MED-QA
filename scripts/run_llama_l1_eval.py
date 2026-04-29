import json, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from peft import PeftModel

LLAMA_MODEL  = "/home/dk/Ayman/medical_qa_thesis/models/modelscope/Meta-Llama-3-8B-Instruct"
ADAPTER_PATH = "/home/dk/Ayman/medical_qa_thesis/results/llama_l1_sft_10k/lora_adapter"
VAL_FILE     = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
OUTPUT_FILE  = "/home/dk/Ayman/medical_qa_thesis/results/llama_l1_eval.txt"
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
        if len(ids)==1: allowed.add(ids[0])
    return sorted(list(allowed))

def extract_choice(text):
    if not text: return None
    t = text.strip().upper()
    if t in VALID: return t
    m = re.search(r'\b([ABCD])\b', t)
    return m.group(1) if m else None

def load_jsonl(path):
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line: data.append(json.loads(line))
    return data

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL, quantization_config=bnb, device_map="auto")
print("Loading adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()

allowed_ids = get_allowed_ids(tokenizer)
processor   = LogitsProcessorList([OnlyABCDProcessor(allowed_ids)])

val_data = load_jsonl(VAL_FILE)
correct  = 0
total    = min(N_EVAL, len(val_data))
for i in range(total):
    prompt = val_data[i]["prompt"] + "\nAnswer:"
    gold   = val_data[i]["answer"]
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                             logits_processor=processor, pad_token_id=tokenizer.eos_token_id)
    pred = extract_choice(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    if pred == gold: correct += 1
    if i % 100 == 0: print(f"Processed {i}/{total}")

result = {"n": total, "correct": correct, "accuracy": correct/total}
print(f"\n===== L1 LLAMA SFT 10k RESULT =====")
print(result)
with open(OUTPUT_FILE, "w") as f: f.write(str(result))
