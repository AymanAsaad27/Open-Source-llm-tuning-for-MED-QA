import json
import re
import torch
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

VALID = {"A", "B", "C", "D"}

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def extract_choice_simple(text: str):
    if text is None:
        return None
    t = text.strip().upper()
    if t in VALID:
        return t
    m = re.search(r"\b([ABCD])\b", t)
    return m.group(1) if m else None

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

def eval_mcq(model, tokenizer, val_data, n=1000):
    model.eval()
    allowed_ids = get_allowed_ids(tokenizer)
    processor = LogitsProcessorList([OnlyABCDProcessor(allowed_ids)])

    correct = 0
    total = min(n, len(val_data))

    for i in range(total):
        prompt = val_data[i]["prompt"] + "\nAnswer:"
        gold = val_data[i]["answer"]

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                logits_processor=processor
            )

        decoded = tokenizer.decode(out[0], skip_special_tokens=True)
        pred_raw = decoded[len(prompt):].strip()
        pred = extract_choice_simple(pred_raw)

        if pred == gold:
            correct += 1

        if i % 100 == 0:
            print(f"Processed {i}/{total}")

    return {"n": total, "correct": correct, "accuracy": correct / total}
