import json

INPUT_PATH = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train.jsonl"
OUTPUT_PATH = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train_30k.jsonl"
N = 30000

count = 0
with open(INPUT_PATH, "r", encoding="utf-8") as fin, open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
    for line in fin:
        if count >= N:
            break
        fout.write(line)
        count += 1

print(f"Saved {count} samples to {OUTPUT_PATH}")
