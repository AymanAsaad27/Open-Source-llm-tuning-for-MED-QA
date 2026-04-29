import json
import random
from datasets import load_dataset

OUTPUT_DPO  = "/home/dk/Ayman/medical_qa_thesis/data/chatdoctor_dpo.jsonl"
OUTPUT_ORPO = "/home/dk/Ayman/medical_qa_thesis/data/chatdoctor_orpo.jsonl"
N = 10000
random.seed(42)

print("Loading ChatDoctor dataset...")
ds = load_dataset("lavita/ChatDoctor-HealthCareMagic-100k", split="train")
print(f"Total samples: {len(ds)}")

data = list(ds)
random.shuffle(data)

# Build pairs: chosen = full correct answer, rejected = vague/wrong response
VAGUE_RESPONSES = [
    "I'm not sure about this. Please consult your doctor for proper diagnosis and treatment.",
    "This could be many things. You should see a specialist for proper evaluation.",
    "Without more information I cannot give a definitive answer. Please visit a doctor.",
    "This is a complex medical issue. I recommend seeking professional medical advice.",
    "I cannot diagnose this remotely. Please consult a healthcare professional.",
    "There are many possible causes. A proper physical examination is needed.",
    "Please see your doctor immediately for proper evaluation and treatment.",
    "This requires a thorough medical examination. I cannot advise without seeing you.",
]

count = 0
skipped = 0

with open(OUTPUT_DPO, "w") as f_dpo, open(OUTPUT_ORPO, "w") as f_orpo:
    for item in data:
        if count >= N:
            break
        try:
            instruction = item["instruction"]
            question    = item["input"].strip()
            answer      = item["output"].strip()

            # Skip very short answers
            if not question or not answer or len(answer) < 100:
                skipped += 1
                continue

            prompt = (
                f"{instruction}\n\n"
                f"Patient: {question}\n\n"
                f"Doctor:"
            )

            chosen   = " " + answer
            rejected = " " + random.choice(VAGUE_RESPONSES)

            record = {
                "prompt":   prompt,
                "chosen":   chosen,
                "rejected": rejected
            }

            f_dpo.write(json.dumps(record)  + "\n")
            f_orpo.write(json.dumps(record) + "\n")
            count += 1

        except Exception as e:
            skipped += 1
            continue

print(f"Saved {count} pairs | Skipped: {skipped}")
