import json
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL  = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"
TRAIN_FILE   = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train.jsonl"
INDEX_DIR    = "/home/dk/Ayman/medical_qa_thesis/results/e4_index_large"
BATCH_SIZE   = 512

import os
os.makedirs(INDEX_DIR, exist_ok=True)

print("Loading training data...")
corpus = []
with open(TRAIN_FILE, "r") as f:
    for line in f:
        line = line.strip()
        if line:
            corpus.append(json.loads(line))
print(f"Corpus size: {len(corpus)}")

print("Loading embedding model...")
embedder = SentenceTransformer(EMBED_MODEL)

print("Encoding corpus in batches...")
all_embeddings = []
texts = [item["prompt"] for item in corpus]

for i in range(0, len(texts), BATCH_SIZE):
    batch = texts[i:i+BATCH_SIZE]
    embs  = embedder.encode(
        batch,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )
    all_embeddings.append(embs)
    if i % 10000 == 0:
        print(f"Encoded {i}/{len(texts)}")

all_embeddings = np.vstack(all_embeddings).astype("float32")
print(f"Embeddings shape: {all_embeddings.shape}")

print("Building FAISS index...")
dim   = all_embeddings.shape[1]
index = faiss.IndexFlatIP(dim)  # Inner product for cosine similarity
index.add(all_embeddings)
print(f"Index size: {index.ntotal}")

print("Saving index and corpus...")
faiss.write_index(index, f"{INDEX_DIR}/medmcqa_full.faiss")
with open(f"{INDEX_DIR}/corpus.pkl", "wb") as f:
    pickle.dump(corpus, f)

print(f"Done! Saved to {INDEX_DIR}")
print(f"Index contains {index.ntotal} medical questions")
