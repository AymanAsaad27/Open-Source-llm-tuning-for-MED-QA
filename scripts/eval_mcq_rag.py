import json
import pickle
import faiss
import torch
from sentence_transformers import SentenceTransformer

# CHANGE THIS to your actual local modelscope path
EMBED_MODEL_PATH = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def extract_choice_simple(text):
    text = text.strip().upper()
    for ch in ["A", "B", "C", "D"]:
        if text == ch:
            return ch
    for ch in ["A", "B", "C", "D"]:
        if f"ANSWER: {ch}" in text:
            return ch
        if text.startswith(ch):
            return ch
    for ch in ["A", "B", "C", "D"]:
        if ch in text[:10]:
            return ch
    return None

class Retriever:
    def __init__(self, index_path, corpus_path):
        self.index = faiss.read_index(index_path)
        with open(corpus_path, "rb") as f:
            self.corpus = pickle.load(f)
        self.embedder = SentenceTransformer(EMBED_MODEL_PATH)

    def retrieve(self, query_text, top_k=3):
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

def build_rag_prompt(question_prompt, retrieved_examples):
    parts = []
    parts.append("You are answering a medical multiple-choice question.")
    parts.append("Use the retrieved reference examples only as supporting context.")
    parts.append("Answer with only one letter: A, B, C, or D.\n")

    for i, ex in enumerate(retrieved_examples, 1):
        parts.append(f"Reference Example {i}:")
        parts.append(ex["prompt"])
        parts.append(f"Correct Answer: {ex['answer']}\n")

    parts.append("Now answer this question:")
    parts.append(question_prompt)
    parts.append("Answer:")

    return "\n".join(parts)

@torch.no_grad()
def eval_mcq_rag(model, tokenizer, val_data, retriever, n=1000, top_k=3):
    correct = 0
    total = min(n, len(val_data))

    for i in range(total):
        ex = val_data[i]
        gold = ex["answer"].strip()

        retrieved = retriever.retrieve(ex["prompt"], top_k=top_k)
        prompt = build_rag_prompt(ex["prompt"], retrieved)

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

        pred_raw = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        pred = extract_choice_simple(pred_raw)

        if pred == gold:
            correct += 1

        if i % 100 == 0:
            print(f"Processed {i}/{total}")

    return {
        "n": total,
        "correct": correct,
        "accuracy": correct / total
    }
