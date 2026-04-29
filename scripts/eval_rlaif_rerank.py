import json
import re
import pickle
import faiss
import torch
from sentence_transformers import SentenceTransformer

EMBED_MODEL_PATH = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def extract_choice(text):
    if text is None:
        return None
    t = text.strip().upper()

    # exact one-letter
    if t in ["A", "B", "C", "D"]:
        return t

    # Answer: A
    m = re.search(r'ANSWER\s*[:\-]?\s*([ABCD])', t)
    if m:
        return m.group(1)

    # Option A / choice A
    m = re.search(r'(OPTION|CHOICE)?\s*([ABCD])', t)
    if m:
        ch = m.group(2)
        if ch in ["A", "B", "C", "D"]:
            return ch

    # first valid letter near start
    for ch in ["A", "B", "C", "D"]:
        if ch in t[:12]:
            return ch

    return None

def is_exact_format(text):
    if text is None:
        return False
    return text.strip().upper() in ["A", "B", "C", "D"]

class Retriever:
    def __init__(self, index_path, corpus_path):
        self.index = faiss.read_index(index_path)
        with open(corpus_path, "rb") as f:
            self.corpus = pickle.load(f)
        self.embedder = SentenceTransformer(EMBED_MODEL_PATH)

    def retrieve(self, query_text, top_k=1):
        q = self.embedder.encode(
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        scores, idxs = self.index.search(q.astype("float32"), top_k)
        results = []
        for i in idxs[0]:
            results.append(self.corpus[int(i)])
        return results

def evidence_support_score(pred_choice, retrieved_examples):
    if pred_choice is None:
        return 0.0
    for ex in retrieved_examples:
        if ex["answer"].strip().upper() == pred_choice:
            return 0.5
    return 0.0

def reward_function(raw_text, pred_choice, retrieved_examples):
    reward = 0.0

    if pred_choice is None:
        reward -= 2.0
        return reward

    reward += 1.0

    if is_exact_format(raw_text):
        reward += 0.2

    reward += evidence_support_score(pred_choice, retrieved_examples)

    return reward

@torch.no_grad()
def eval_rlaif_rerank(model, tokenizer, val_data, retriever, n=1000, num_candidates=4, retrieval_k=1):
    correct = 0
    total = min(n, len(val_data))

    for i in range(total):
        ex = val_data[i]
        prompt = ex["prompt"] + "\nAnswer:"
        gold = ex["answer"].strip().upper()

        retrieved = retriever.retrieve(ex["prompt"], top_k=retrieval_k)

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            num_return_sequences=num_candidates,
            pad_token_id=tokenizer.eos_token_id,
        )

        candidates = []
        for out in outputs:
            raw_text = tokenizer.decode(
                out[inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()

            pred_choice = extract_choice(raw_text)
            reward = reward_function(raw_text, pred_choice, retrieved)

            candidates.append({
                "raw_text": raw_text,
                "pred_choice": pred_choice,
                "reward": reward
            })

        best = max(candidates, key=lambda x: x["reward"])
        final_pred = best["pred_choice"]

        if final_pred == gold:
            correct += 1

        if i % 100 == 0:
            print(f"Processed {i}/{total}")
            print("Gold:", gold)
            print("Best candidate:", best)
            print("All candidates:", candidates[:4])

    return {
        "n": total,
        "correct": correct,
        "accuracy": correct / total
    }
