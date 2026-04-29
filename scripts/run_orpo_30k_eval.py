import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import sys
sys.path.append('/home/dk/Ayman/medical_qa_thesis/scripts')
from eval_mcq import load_jsonl, eval_mcq

BASE_MODEL   = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH = "/home/dk/Ayman/medical_qa_thesis/results/orpo_30k/lora_adapter"
VAL_FILE     = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
N_EVAL       = 1000

print("Loading validation data...")
val_data = load_jsonl(VAL_FILE)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading base model in 4-bit...")
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")

print("Loading ORPO 30k adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()

print("Running ORPO 30k evaluation...")
result = eval_mcq(model, tokenizer, val_data, n=N_EVAL)

print("\n===== ORPO 30k RESULT =====")
print(result)
