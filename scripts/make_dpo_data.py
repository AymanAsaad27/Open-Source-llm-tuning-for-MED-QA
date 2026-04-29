import json
import random

INPUT_PATH = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train_30k.jsonl"
OUTPUT_PATH = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_dpo_5k.jsonl"
N = 5000

ALL_CHOICES = ["A", "B", "C", "D"]

random.seed(42)

count = 0
with open(INPUT_PATH, "r", encoding="utf-8") as fin, open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
    for line in fin:
        if count >= N:
            break

        ex = json.loads(line)
        prompt = ex["prompt"] + "\nAnswer:"
        gold = ex["answer"].strip()

        wrong_choices = [c for c in ALL_CHOICES if c != gold]
        rejected = random.choice(wrong_choices)

        out = {
            "prompt": prompt,
            "chosen": " " + gold,
            "rejected": " " + rejected
        }

        fout.write(json.dumps(out, ensure_ascii=False) + "\n")
        count += 1

print(f"Saved {count} DPO samples to {OUTPUT_PATH}")
