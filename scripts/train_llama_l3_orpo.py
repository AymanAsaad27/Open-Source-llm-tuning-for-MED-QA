import os, json, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from trl import ORPOTrainer, ORPOConfig

LLAMA_MODEL = "/home/dk/Ayman/medical_qa_thesis/models/modelscope/Meta-Llama-3-8B-Instruct"
SFT_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/llama_l2_sft_30k/lora_adapter"
DATA_FILE   = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_orpo_30k.jsonl"
OUTPUT_DIR  = "/home/dk/Ayman/medical_qa_thesis/results/llama_l3_orpo"

print("Loading dataset...")
data = []
with open(DATA_FILE) as f:
    for line in f:
        line = line.strip()
        if line: data.append(json.loads(line))
print(f"Train size: {len(data)}")
dataset = Dataset.from_list(data)

tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL, quantization_config=bnb, device_map="auto")
model.config.use_cache = False
model = PeftModel.from_pretrained(model, SFT_ADAPTER, is_trainable=True)
model.config.use_cache = False

config = ORPOConfig(
    output_dir=OUTPUT_DIR, per_device_train_batch_size=1,
    gradient_accumulation_steps=8, learning_rate=1e-5,
    num_train_epochs=1, logging_steps=50, save_steps=500,
    save_total_limit=2, report_to="none", max_length=512,
    max_prompt_length=256, remove_unused_columns=False,
    fp16=True, max_grad_norm=1.0, beta=0.1)

trainer = ORPOTrainer(model=model, args=config,
                      train_dataset=dataset, tokenizer=tokenizer)
print("Starting L3 ORPO training...")
trainer.train()

os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
print("Done. Saved to:", OUTPUT_DIR)
