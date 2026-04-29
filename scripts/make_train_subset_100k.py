import json

INPUT_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train.jsonl"
OUTPUT_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train_100k.jsonl"
N = 100000

count = 0
with open(INPUT_FILE, "r", encoding="utf-8") as fin, open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
    for line in fin:
        if count >= N:
            break
        fout.write(line)
        count += 1

print(f"Saved {count} samples to {OUTPUT_FILE}")
