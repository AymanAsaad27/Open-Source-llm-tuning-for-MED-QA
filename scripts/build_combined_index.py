import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import os

EMBED_MODEL      = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"
MEDMCQA_INDEX    = "/home/dk/Ayman/medical_qa_thesis/results/e4_index_large"
USMLE_INDEX      = "/home/dk/Ayman/medical_qa_thesis/results/usmle_index"
COMBINED_INDEX   = "/home/dk/Ayman/medical_qa_thesis/results/combined_index"
BATCH_SIZE       = 512

os.makedirs(COMBINED_INDEX, exist_ok=True)

print("Loading MedMCQA corpus and index...")
medmcqa_index = faiss.read_index(f"{MEDMCQA_INDEX}/medmcqa_full.faiss")
with open(f"{MEDMCQA_INDEX}/corpus.pkl","rb") as f:
    medmcqa_corpus = pickle.load(f)
print(f"MedMCQA: {len(medmcqa_corpus)} entries")

print("Loading USMLE corpus and index...")
usmle_index = faiss.read_index(f"{USMLE_INDEX}/usmle_train.faiss")
with open(f"{USMLE_INDEX}/corpus.pkl","rb") as f:
    usmle_corpus = pickle.load(f)
print(f"USMLE: {len(usmle_corpus)} entries")

print("Combining corpora...")
combined_corpus = medmcqa_corpus + usmle_corpus
print(f"Combined corpus: {len(combined_corpus)} entries")

print("Extracting embeddings from both indexes...")
medmcqa_vecs = faiss.rev_swig_ptr(
    medmcqa_index.get_xb(), medmcqa_index.ntotal * medmcqa_index.d
).reshape(medmcqa_index.ntotal, medmcqa_index.d).copy()

usmle_vecs = faiss.rev_swig_ptr(
    usmle_index.get_xb(), usmle_index.ntotal * usmle_index.d
).reshape(usmle_index.ntotal, usmle_index.d).copy()

print(f"MedMCQA vectors: {medmcqa_vecs.shape}")
print(f"USMLE vectors:   {usmle_vecs.shape}")

print("Building combined FAISS index...")
all_vecs = np.vstack([medmcqa_vecs, usmle_vecs]).astype("float32")
print(f"Combined vectors: {all_vecs.shape}")

dim   = all_vecs.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(all_vecs)
print(f"Combined index size: {index.ntotal}")

print("Saving combined index and corpus...")
faiss.write_index(index, f"{COMBINED_INDEX}/combined.faiss")
with open(f"{COMBINED_INDEX}/corpus.pkl","wb") as f:
    pickle.dump(combined_corpus, f)

print(f"Done! Combined index saved to {COMBINED_INDEX}")
print(f"Total entries: {index.ntotal}")
