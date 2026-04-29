import json, os, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

LLAMA_MODEL = "/home/dk/Ayman/medical_qa_thesis/models/modelscope/Meta-Llama-3-8B-Instruct"
TRAIN_FILE  = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_train_30k.jsonl"
OUTPUT_DIR  = "/home/dk/Ayman/medical_qa_thesis/results/llama_l2_sft_30k"
MAX_LEN     = 512

def load_jsonl(path, limit=None):
    data = []
    with open(path) as f:
        for i,line in enumerate(f):
            if limit and i>=limit: break
            line = line.strip()
            if line: data.append(json.loads(line))
    return data

print("Loading dataset...")
train_data = load_jsonl(TRAIN_FILE)
train_ds   = Dataset.from_list(train_data)
print(f"Train size: {len(train_ds)}")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print("Loading model in 4-bit...")
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL, quantization_config=bnb, device_map="auto")
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(r=8, lora_alpha=16,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

def tokenize(batch):
    full_texts   = [p+"\nAnswer: "+a for p,a in zip(batch["prompt"],batch["answer"])]
    prompt_texts = [p+"\nAnswer:" for p in batch["prompt"]]
    enc_full   = tokenizer(full_texts, truncation=True, max_length=MAX_LEN, padding="max_length")
    enc_prompt = tokenizer(prompt_texts, truncation=True, max_length=MAX_LEN, padding="max_length")
    labels = []
    for full_ids, prompt_ids in zip(enc_full["input_ids"], enc_prompt["input_ids"]):
        lab = full_ids.copy()
        try: plen = prompt_ids.index(tokenizer.pad_token_id)
        except: plen = len(prompt_ids)
        for i in range(plen): lab[i] = -100
        labels.append(lab)
    enc_full["labels"] = labels
    return enc_full

print("Tokenizing...")
train_tok = train_ds.map(tokenize, batched=True, batch_size=8)
train_tok.set_format(type="torch", columns=["input_ids","attention_mask","labels"])

args = TrainingArguments(
    output_dir=OUTPUT_DIR, per_device_train_batch_size=1,
    gradient_accumulation_steps=8, num_train_epochs=1,
    learning_rate=1e-4, logging_steps=50, save_steps=500,
    save_total_limit=2, fp16=True, report_to=[])

trainer = Trainer(model=model, args=args, train_dataset=train_tok)
print("Starting L2 SFT 30k training...")
trainer.train()

os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "tokenizer"))
print("Done. Saved to:", OUTPUT_DIR)
