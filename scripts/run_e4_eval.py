import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

from eval_mcq_rag import load_jsonl, eval_mcq_rag, Retriever

BASE_MODEL_PATH = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
VAL_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"

INDEX_PATH = "/home/dk/Ayman/medical_qa_thesis/results/e4_index/medmcqa_30k.faiss"
CORPUS_PATH = "/home/dk/Ayman/medical_qa_thesis/results/e4_index/corpus.pkl"

N_EVAL = 1000

if len(sys.argv) > 1:
    TOP_K = int(sys.argv[1])
else:
    TOP_K = 3

print(f"Running E4 with TOP_K={TOP_K}")

print("Loading validation data...")
val_data = load_jsonl(VAL_FILE)

print("Loading retriever...")
retriever = Retriever(INDEX_PATH, CORPUS_PATH)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading base model in 4-bit...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    quantization_config=bnb_config,
    device_map="auto",
)

print("Loading E2 adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

print("Running E4 RAG evaluation...")
result = eval_mcq_rag(
    model=model,
    tokenizer=tokenizer,
    val_data=val_data,
    retriever=retriever,
    n=N_EVAL,
    top_k=TOP_K
)

print("\n===== E4 RESULT =====")
print({"top_k": TOP_K, **result})
