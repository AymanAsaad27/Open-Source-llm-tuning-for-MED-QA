import os
import json
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

TRAIN_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train_30k.jsonl"
OUT_DIR = "/home/dk/Ayman/medical_qa_thesis/results/e4_index"

# CHANGE THIS after snapshot_download prints the actual local path
EMBED_MODEL_PATH = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"

os.makedirs(OUT_DIR, exist_ok=True)

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data

print("Loading train data...")
train_data = load_jsonl(TRAIN_FILE)
print("Train size:", len(train_data))

texts = [x["prompt"] for x in train_data]

print("Loading embedding model from local path...")
embedder = SentenceTransformer(EMBED_MODEL_PATH)

print("Encoding corpus...")
embeddings = embedder.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)

print("Embeddings shape:", embeddings.shape)

dim = embeddings.shape[1]
print("Building FAISS index...")
index = faiss.IndexFlatIP(dim)
index.add(embeddings.astype(np.float32))

faiss.write_index(index, os.path.join(OUT_DIR, "medmcqa_30k.faiss"))

with open(os.path.join(OUT_DIR, "corpus.pkl"), "wb") as f:
    pickle.dump(train_data, f)

print("Saved index and corpus to:", OUT_DIR)
