import json
import pickle
import faiss
import torch
import sys
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

EMBED_MODEL  = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"
BASE_MODEL   = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
SFT_ADAPTER  = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
INDEX_DIR    = "/home/dk/Ayman/medical_qa_thesis/results/e4_index_large"
VAL_FILE     = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
N_EVAL       = 1000

def extract_choice(text):
    text = text.strip().upper()
    for ch in ["A","B","C","D"]:
        if text == ch:
            return ch
    for ch in ["A","B","C","D"]:
        if text.startswith(ch):
            return ch
    return None

def build_rag_prompt(question_prompt, retrieved):
    parts = [
        "You are a medical expert answering a multiple-choice question.",
        "Here are similar reference questions with correct answers:\n"
    ]
    for i, ex in enumerate(retrieved, 1):
        parts.append(f"Reference {i}:")
        parts.append(ex["prompt"])
        parts.append(f"Correct Answer: {ex['answer']}\n")
    parts.append("Now answer this question:")
    parts.append(question_prompt)
    parts.append("Answer:")
    return "\n".join(parts)

print("Loading validation data...")
val_data = []
with open(VAL_FILE) as f:
    for line in f:
        line = line.strip()
        if line:
            val_data.append(json.loads(line))
val_data = val_data[:N_EVAL]

print("Loading retriever and index...")
embedder = SentenceTransformer(EMBED_MODEL)
index    = faiss.read_index(f"{INDEX_DIR}/medmcqa_full.faiss")
with open(f"{INDEX_DIR}/corpus.pkl", "rb") as f:
    corpus = pickle.load(f)
print(f"Index loaded with {index.ntotal} entries")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading model...")
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(model, SFT_ADAPTER)
model.eval()

# Test different top-k values
for top_k in [1, 2, 3]:
    correct = 0
    print(f"\nEvaluating RAG with top_k={top_k}...")
    for i, item in enumerate(val_data):
        query = item["prompt"]
        gold  = item["answer"]

        # Retrieve
        q_emb   = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        _, idxs = index.search(q_emb.astype("float32"), top_k)
        retrieved = [corpus[int(j)] for j in idxs[0]]

        prompt = build_rag_prompt(query, retrieved)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        pred    = extract_choice(decoded)
        if pred == gold:
            correct += 1

        if i % 100 == 0:
            print(f"  Processed {i}/{N_EVAL} | Correct: {correct}")

    accuracy = correct / N_EVAL
    print(f"\n===== RAG LARGE INDEX top_k={top_k} =====")
    print(f"Correct: {correct}/{N_EVAL} | Accuracy: {accuracy:.4f}")
