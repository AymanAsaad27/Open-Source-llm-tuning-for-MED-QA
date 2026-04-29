from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import torch
from eval_mcq import load_jsonl, eval_mcq

BASE_MODEL_PATH = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
VAL_FILE = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
N_EVAL = 1000

print("Loading validation data...")
val_data = load_jsonl(VAL_FILE)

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

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

print("Running E2 evaluation...")
result = eval_mcq(model, tokenizer, val_data, n=N_EVAL)

print("\n===== E2 RESULT =====")
print(result)
