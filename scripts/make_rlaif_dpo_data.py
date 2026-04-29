import json

INPUT_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_rlaif_preds_5k.jsonl"
OUTPUT_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_rlaif_dpo_5k.jsonl"

count_total = 0
count_used = 0
count_pred_none = 0
count_correct = 0

with open(INPUT_FILE, "r", encoding="utf-8") as fin, open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
    for line in fin:
        count_total += 1
        ex = json.loads(line)

        prompt = ex["prompt"]
        gold = ex["gold"]
        pred = ex["pred"]

        if pred is None:
            count_pred_none += 1
            continue

        if pred not in ["A", "B", "C", "D"]:
            count_pred_none += 1
            continue

        if pred == gold:
            count_correct += 1
            continue

        out = {
            "prompt": prompt,
            "chosen": " " + gold,
            "rejected": " " + pred
        }

        fout.write(json.dumps(out, ensure_ascii=False) + "\n")
        count_used += 1

print("Total processed:", count_total)
print("Skipped invalid/None predictions:", count_pred_none)
print("Skipped correct predictions:", count_correct)
print("Preference pairs saved:", count_used)
print("Saved to:", OUTPUT_FILE)
