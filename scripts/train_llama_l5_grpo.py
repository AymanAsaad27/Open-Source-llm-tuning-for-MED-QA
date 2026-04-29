import os, json, re, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import GRPOTrainer, GRPOConfig

LLAMA_MODEL = "/home/dk/Ayman/medical_qa_thesis/models/modelscope/Meta-Llama-3-8B-Instruct"
SFT_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/llama_l2_sft_30k/lora_adapter"
TRAIN_FILE  = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train.jsonl"
OUTPUT_DIR  = "/home/dk/Ayman/medical_qa_thesis/results/llama_l5_grpo"
N_TRAIN     = 10000
VALID       = {"A","B","C","D"}

def extract_choice(text):
    if not text: return None
    t = text.strip().upper()
    if t in VALID: return t
    m = re.search(r'\b([ABCD])\b', t)
    return m.group(1) if m else None

def reward_fn(completions, prompts, gold_answer, **kwargs):
    rewards = []
    for completion, gold in zip(completions, gold_answer):
        text = completion[0].get("content","") if isinstance(completion,list) else str(completion)
        pred = extract_choice(text)
        rewards.append(1.0 if pred==gold else -1.0)
    return rewards

print("Loading training data...")
data = []
with open(TRAIN_FILE) as f:
    for line in f:
        line = line.strip()
        if line:
            obj = json.loads(line)
            data.append({"prompt": obj["prompt"]+"\nAnswer:", "gold_answer": obj["answer"]})
data = data[:N_TRAIN]
print(f"Train size: {len(data)}")
dataset = Dataset.from_list(data)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

print("Loading merged SFT model...")
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL, quantization_config=bnb, device_map="auto")
model.config.use_cache = False

lora_config = LoraConfig(r=8, lora_alpha=16,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")

config = GRPOConfig(
    output_dir=OUTPUT_DIR, num_train_epochs=1,
    per_device_train_batch_size=1, gradient_accumulation_steps=8,
    learning_rate=1e-5, bf16=True, logging_steps=50,
    save_steps=500, save_total_limit=2, report_to=[],
    max_completion_length=1, num_generations=4,
    temperature=0.7, remove_unused_columns=False, beta=0.01)

trainer = GRPOTrainer(model=model, args=config,
                      train_dataset=dataset,
                      reward_funcs=reward_fn,
                      peft_config=lora_config)

print("Starting L5 GRPO training...")
trainer.train()

os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
print("Done. Saved to:", OUTPUT_DIR)
