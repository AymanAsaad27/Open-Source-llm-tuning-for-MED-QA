import json, re, torch, pickle, faiss
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from peft import PeftModel
from sentence_transformers import SentenceTransformer
import os

MISTRAL_MODEL   = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
MISTRAL_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
LLAMA_MODEL     = "/home/dk/Ayman/medical_qa_thesis/models/modelscope/Meta-Llama-3-8B-Instruct"
LLAMA_ADAPTER   = "/home/dk/Ayman/medical_qa_thesis/results/llama_l2_sft_30k/lora_adapter"
EMBED_MODEL     = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR       = "/home/dk/Ayman/medical_qa_thesis/results/e4_index_large"
OUTPUT_FILE     = "/home/dk/Ayman/medical_qa_thesis/results/medqa_usmle_eval.txt"
N_EVAL          = 500
VALID           = {"A","B","C","D"}

class OnlyABCDProcessor(LogitsProcessor):
    def __init__(self, ids): self.ids = set(ids)
    def __call__(self, input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        mask[:, list(self.ids)] = 0
        return scores + mask

def get_allowed_ids(tok):
    allowed = set()
    for c in ["A","B","C","D"," A"," B"," C"," D","\nA","\nB","\nC","\nD"]:
        ids = tok.encode(c, add_special_tokens=False)
        if len(ids)==1: allowed.add(ids[0])
    return sorted(list(allowed))

def extract_choice(text):
    if not text: return None
    t = text.strip().upper()
    if t in VALID: return t
    m = re.search(r'\b([ABCD])\b', t)
    return m.group(1) if m else None

def make_prompt(item, retrieved=None):
    q    = item["question"]
    opts = item["options"]
    opt_text = "\n".join([f"{k}) {v}" for k,v in opts.items()])
    if retrieved:
        parts = ["You are a medical expert. Use reference examples to help answer.\n"]
        for i,ex in enumerate(retrieved[:2],1):
            parts.append(f"Reference {i}: {ex['prompt'][:150]}... Answer: {ex['answer']}")
        parts.append(f"\nQuestion:\n{q}\n\nOptions:\n{opt_text}\n\nAnswer with only A, B, C, or D.\nAnswer:")
        return "\n".join(parts)
    return (f"You are a medical expert.\n\nQuestion:\n{q}\n\n"
            f"Options:\n{opt_text}\n\nAnswer with only A, B, C, or D.\nAnswer:")

def evaluate(model, tokenizer, processor, data, embedder=None, index=None, corpus=None, use_rag=False, n=500, label=""):
    correct = 0
    total   = min(n, len(data))
    for i in range(total):
        item = data[i]
        gold = item["answer_idx"]
        if use_rag and embedder and index and corpus:
            q_emb        = embedder.encode([item["question"]], convert_to_numpy=True, normalize_embeddings=True)
            _, idxs      = index.search(q_emb.astype("float32"), 3)
            retrieved    = [{"prompt":corpus[int(j)]["prompt"],"answer":corpus[int(j)]["answer"]} for j in idxs[0]]
            prompt       = make_prompt(item, retrieved)
        else:
            prompt = make_prompt(item)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                 logits_processor=processor, pad_token_id=tokenizer.eos_token_id)
        pred = extract_choice(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        if pred == gold: correct += 1
        if i % 100 == 0: print(f"  [{label}] Processed {i}/{total} | Correct: {correct}")
    acc = correct/total
    print(f"\n  [{label}] Result: {correct}/{total} = {acc:.4f}")
    return acc

# Load dataset
print("Loading MedQA-USMLE test set...")
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from datasets import load_dataset
ds      = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
data    = list(ds)[:N_EVAL]
print(f"Evaluating on {len(data)} samples")

# Load RAG
print("Loading RAG index...")
embedder = SentenceTransformer(EMBED_MODEL)
index    = faiss.read_index(f"{INDEX_DIR}/medmcqa_full.faiss")
with open(f"{INDEX_DIR}/corpus.pkl","rb") as f:
    corpus = pickle.load(f)
print(f"RAG index: {index.ntotal} entries")

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)

results = {}

# ── Mistral evaluations ───────────────────────────────────────────────────────
print("\n=== Evaluating Mistral-7B ===")
tok_m = AutoTokenizer.from_pretrained(MISTRAL_MODEL, use_fast=True)
if tok_m.pad_token is None: tok_m.pad_token = tok_m.eos_token
proc_m = LogitsProcessorList([OnlyABCDProcessor(get_allowed_ids(tok_m))])

print("Loading Mistral baseline...")
m_base = AutoModelForCausalLM.from_pretrained(MISTRAL_MODEL, quantization_config=bnb, device_map="auto")
m_base.eval()
results["Mistral Baseline"] = evaluate(m_base, tok_m, proc_m, data, label="Mistral-Base")

print("Loading Mistral SFT+RAG...")
m_ft = PeftModel.from_pretrained(m_base, MISTRAL_ADAPTER)
m_ft.eval()
results["Mistral SFT+RAG"] = evaluate(m_ft, tok_m, proc_m, data,
                                       embedder=embedder, index=index, corpus=corpus,
                                       use_rag=True, label="Mistral-SFT+RAG")
del m_base, m_ft
torch.cuda.empty_cache()

# ── LLaMA evaluations ─────────────────────────────────────────────────────────
print("\n=== Evaluating LLaMA-3-8B ===")
tok_l = AutoTokenizer.from_pretrained(LLAMA_MODEL, use_fast=True)
if tok_l.pad_token is None: tok_l.pad_token = tok_l.eos_token
proc_l = LogitsProcessorList([OnlyABCDProcessor(get_allowed_ids(tok_l))])

print("Loading LLaMA baseline...")
l_base = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL, quantization_config=bnb, device_map="auto")
l_base.eval()
results["LLaMA Baseline"] = evaluate(l_base, tok_l, proc_l, data, label="LLaMA-Base")

print("Loading LLaMA SFT+RAG...")
l_ft = PeftModel.from_pretrained(l_base, LLAMA_ADAPTER)
l_ft.eval()
results["LLaMA SFT+RAG"] = evaluate(l_ft, tok_l, proc_l, data,
                                      embedder=embedder, index=index, corpus=corpus,
                                      use_rag=True, label="LLaMA-SFT+RAG")

# ── Final summary ─────────────────────────────────────────────────────────────
print("\n\n===== MedQA-USMLE GENERALIZATION RESULTS =====")
for name, acc in results.items():
    print(f"{name:30s}: {acc:.4f} ({acc*100:.1f}%)")

with open(OUTPUT_FILE, "w") as f:
    f.write("MedQA-USMLE Generalization Results\n")
    f.write("="*50 + "\n")
    for name, acc in results.items():
        f.write(f"{name}: {acc:.4f} ({acc*100:.1f}%)\n")
print(f"\nSaved to {OUTPUT_FILE}")
