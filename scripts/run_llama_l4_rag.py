import json, re, torch, pickle, faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from peft import PeftModel
from sentence_transformers import SentenceTransformer

LLAMA_MODEL  = "/home/dk/Ayman/medical_qa_thesis/models/modelscope/Meta-Llama-3-8B-Instruct"
ADAPTER_PATH = "/home/dk/Ayman/medical_qa_thesis/results/llama_l2_sft_30k/lora_adapter"
EMBED_MODEL  = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR    = "/home/dk/Ayman/medical_qa_thesis/results/e4_index_large"
VAL_FILE     = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
OUTPUT_FILE  = "/home/dk/Ayman/medical_qa_thesis/results/llama_l4_rag_eval.txt"
N_EVAL  = 1000
TOP_K   = 3
VALID   = {"A","B","C","D"}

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

def build_rag_prompt(question_prompt, retrieved):
    parts = ["You are a medical expert. Use reference examples to help answer.\n"]
    for i,ex in enumerate(retrieved[:2],1):
        parts.append(f"Reference {i}: {ex['prompt'][:150]}... Answer: {ex['answer']}")
    parts.append(f"\nQuestion:\n{question_prompt}\n\nAnswer with only A, B, C, or D.\nAnswer:")
    return "\n".join(parts)

print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()

allowed_ids = get_allowed_ids(tokenizer)
processor   = LogitsProcessorList([OnlyABCDProcessor(allowed_ids)])

print("Loading RAG index...")
embedder = SentenceTransformer(EMBED_MODEL)
index    = faiss.read_index(f"{INDEX_DIR}/medmcqa_full.faiss")
with open(f"{INDEX_DIR}/corpus.pkl","rb") as f:
    corpus = pickle.load(f)
print(f"Index loaded: {index.ntotal} entries")

val_data = []
with open(VAL_FILE) as f:
    for line in f:
        line = line.strip()
        if line: val_data.append(json.loads(line))

correct = 0
total   = min(N_EVAL, len(val_data))
for i in range(total):
    item  = val_data[i]
    gold  = item["answer"]
    q_emb = embedder.encode([item["prompt"]], convert_to_numpy=True, normalize_embeddings=True)
    _, idxs = index.search(q_emb.astype("float32"), TOP_K)
    retrieved = [{"prompt":corpus[int(j)]["prompt"],"answer":corpus[int(j)]["answer"]} for j in idxs[0]]
    prompt = build_rag_prompt(item["prompt"], retrieved)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                             logits_processor=processor, pad_token_id=tokenizer.eos_token_id)
    pred = extract_choice(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    if pred == gold: correct += 1
    if i % 100 == 0: print(f"Processed {i}/{total}")

result = {"n": total, "correct": correct, "accuracy": correct/total, "top_k": TOP_K}
print(f"\n===== L4 LLAMA RAG RESULT =====")
print(result)
with open(OUTPUT_FILE, "w") as f: f.write(str(result))
