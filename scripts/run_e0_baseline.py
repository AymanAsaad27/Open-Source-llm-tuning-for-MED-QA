import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
VAL_FILE = "../data/medmcqa_val.jsonl"
N_EVAL = 1000

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def extract_choice(text):
    text = text.strip()
    for c in ["A", "B", "C", "D"]:
        if text.startswith(c):
            return c
    return None

print("Loading validation dataset...")
val_data = load_jsonl(VAL_FILE)

print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

model.eval()

correct = 0
total = min(N_EVAL, len(val_data))

for i in range(total):
    prompt = val_data[i]["prompt"] + "\nAnswer:"
    gold = val_data[i]["answer"]

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False
        )

    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    pred = extract_choice(decoded[len(prompt):])

    if pred == gold:
        correct += 1

    if i % 100 == 0:
        print(f"Processed {i}/{total}")

accuracy = correct / total

print("\n===== E0 RESULT =====")
print("Model:", MODEL_NAME)
print("Samples:", total)
print("Correct:", correct)
print("Accuracy:", accuracy)
