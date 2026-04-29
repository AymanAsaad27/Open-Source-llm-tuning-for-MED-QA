import json
import pickle
import faiss
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

EMBED_MODEL = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR   = "/home/dk/Ayman/medical_qa_thesis/results/usmle_index"
BATCH_SIZE  = 512

os.makedirs(INDEX_DIR, exist_ok=True)

print("Loading MedQA-USMLE training data...")
ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="train")
print(f"Train size: {len(ds)}")

corpus = []
for item in ds:
    opts     = item["options"]
    opt_text = "\n".join([f"{k}) {v}" for k,v in opts.items()])
    prompt   = (f"You are a medical expert.\n\nQuestion:\n{item['question']}\n\n"
                f"Options:\n{opt_text}\n\nAnswer with only A, B, C, or D.")
    corpus.append({
        "prompt": prompt,
        "answer": item["answer_idx"]
    })

print(f"Corpus size: {len(corpus)}")

print("Loading embedding model...")
embedder = SentenceTransformer(EMBED_MODEL)

print("Encoding corpus...")
texts = [item["prompt"] for item in corpus]
all_embeddings = []
for i in range(0, len(texts), BATCH_SIZE):
    batch = texts[i:i+BATCH_SIZE]
    embs  = embedder.encode(batch, convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=False)
    all_embeddings.append(embs)
    if i % 2000 == 0:
        print(f"Encoded {i}/{len(texts)}")

all_embeddings = np.vstack(all_embeddings).astype("float32")
print(f"Embeddings shape: {all_embeddings.shape}")

print("Building FAISS index...")
dim   = all_embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(all_embeddings)
print(f"Index size: {index.ntotal}")

print("Saving index and corpus...")
faiss.write_index(index, f"{INDEX_DIR}/usmle_train.faiss")
with open(f"{INDEX_DIR}/corpus.pkl", "wb") as f:
    pickle.dump(corpus, f)

print(f"Done! Saved to {INDEX_DIR}")
print(f"Index contains {index.ntotal} USMLE questions")
