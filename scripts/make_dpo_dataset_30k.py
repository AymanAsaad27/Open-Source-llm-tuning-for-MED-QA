import json
import random

INPUT       = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train.jsonl"
OUTPUT_DPO  = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_dpo_30k.jsonl"
OUTPUT_ORPO = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_orpo_30k.jsonl"
N = 30000
random.seed(42)

data = []
with open(INPUT, "r") as f:
    for line in f:
        line = line.strip()
        if line:
            data.append(json.loads(line))

random.shuffle(data)
data = data[:N]

count = 0
with open(OUTPUT_DPO, "w") as f_dpo, open(OUTPUT_ORPO, "w") as f_orpo:
    for item in data:
        try:
            prompt  = item["prompt"] + "\nAnswer:"
            chosen  = " " + item["answer"]
            wrong   = [o for o in ["A","B","C","D"] if o != item["answer"]]
            rejected = " " + random.choice(wrong)
            record  = {
                "prompt":   prompt,
                "chosen":   chosen,
                "rejected": rejected
            }
            f_dpo.write(json.dumps(record)  + "\n")
            f_orpo.write(json.dumps(record) + "\n")
            count += 1
        except Exception as e:
            continue

print(f"Saved {count} pairs")
