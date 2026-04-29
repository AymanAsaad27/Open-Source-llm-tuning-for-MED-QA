import json, re, torch, pickle, faiss
import numpy as np, os
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from collections import defaultdict

MISTRAL_MODEL   = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
MISTRAL_ADAPTER = "/home/dk/Ayman/medical_qa_thesis/results/e1_mistral7b_qlora_30k/lora_adapter"
LLAMA_MODEL     = "/home/dk/Ayman/medical_qa_thesis/models/modelscope/Meta-Llama-3-8B-Instruct"
LLAMA_ADAPTER   = "/home/dk/Ayman/medical_qa_thesis/results/llama_l2_sft_30k/lora_adapter"
EMBED_MODEL     = "/home/b421/.cache/modelscope/hub/models/sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR       = "/home/dk/Ayman/medical_qa_thesis/results/e4_index_large"
VAL_FILE        = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
OUTPUT_FILE     = "/home/dk/Ayman/medical_qa_thesis/results/error_analysis.json"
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

def get_confidence(model, tokenizer, prompt, allowed_ids):
    inputs = tokenizer(prompt, return_tensors="pt",
                      truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        out    = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                logits_processor=LogitsProcessorList([OnlyABCDProcessor(allowed_ids)]),
                                pad_token_id=tokenizer.eos_token_id)
        pred   = extract_choice(tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
        output = model(**inputs, return_dict=True)
        logits = output.logits[0, -1, :]

    scores = {}
    for letter in ["A","B","C","D"]:
        for prefix in [" ","","\n"]:
            ids = tokenizer.encode(prefix+letter, add_special_tokens=False)
            if len(ids)==1 and ids[0] in set(allowed_ids):
                scores[letter] = logits[ids[0]].item()
                break
        if letter not in scores:
            scores[letter] = 0.0

    max_s = max(scores.values())
    exp_s = {k: np.exp(v-max_s) for k,v in scores.items()}
    total = sum(exp_s.values())
    probs = {k: v/total for k,v in exp_s.items()}
    return pred, probs

def classify_error(gold, base_pred, ft_pred, base_conf, ft_conf):
    """Classify error type based on predictions and confidence"""
    ft_conf_correct  = ft_conf.get(gold, 0)
    ft_conf_wrong    = ft_conf.get(ft_pred, 0) if ft_pred else 0
    base_conf_wrong  = base_conf.get(base_pred, 0) if base_pred else 0

    if ft_pred == gold:
        return "correct"

    # Both wrong
    if base_pred != gold and ft_pred != gold:
        if ft_conf_wrong > 0.7:
            return "overconfident_error"    # model very confident but wrong
        elif ft_conf_correct > 0.3:
            return "near_miss"              # correct answer has some probability
        else:
            return "knowledge_gap"          # model has no idea

    # FT wrong but base correct
    if base_pred == gold and ft_pred != gold:
        return "fine_tuning_regression"     # fine-tuning made it worse

    return "other_error"

print("Loading validation data...")
val_data = []
with open(VAL_FILE) as f:
    for line in f:
        line = line.strip()
        if line: val_data.append(json.loads(line))
val_data = val_data[:N_EVAL]

print("Loading RAG index...")
embedder = SentenceTransformer(EMBED_MODEL)
index    = faiss.read_index(f"{INDEX_DIR}/medmcqa_full.faiss")
with open(f"{INDEX_DIR}/corpus.pkl","rb") as f:
    corpus = pickle.load(f)

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)

def run_analysis(model_name, model, tokenizer, allowed_ids, label):
    errors       = defaultdict(list)
    correct_conf = []
    wrong_conf   = []
    total = len(val_data)

    for i, item in enumerate(val_data):
        prompt = item["prompt"] + "\nAnswer:"
        gold   = item["answer"]
        pred, probs = get_confidence(model, tokenizer, prompt, allowed_ids)

        conf_pred    = probs.get(pred, 0) if pred else 0
        conf_correct = probs.get(gold, 0)

        if pred == gold:
            correct_conf.append(conf_pred)
            errors["correct"].append({
                "question": item["prompt"][:100],
                "gold": gold, "pred": pred,
                "confidence": round(conf_pred, 3)
            })
        else:
            wrong_conf.append(conf_pred)
            # Classify error type
            if conf_pred > 0.7:
                etype = "overconfident_error"
            elif conf_correct > 0.3:
                etype = "near_miss"
            else:
                etype = "knowledge_gap"

            errors[etype].append({
                "question":   item["prompt"][:150],
                "gold":       gold,
                "pred":       pred,
                "confidence": round(conf_pred, 3),
                "conf_correct": round(conf_correct, 3)
            })

        if i % 100 == 0:
            print(f"  [{label}] Processed {i}/{total}")

    # Compute calibration
    avg_correct_conf = np.mean(correct_conf) if correct_conf else 0
    avg_wrong_conf   = np.mean(wrong_conf)   if wrong_conf   else 0

    summary = {
        "model":             model_name,
        "total":             total,
        "correct":           len(errors["correct"]),
        "accuracy":          round(len(errors["correct"])/total, 4),
        "error_breakdown": {
            "knowledge_gap":          len(errors["knowledge_gap"]),
            "overconfident_error":    len(errors["overconfident_error"]),
            "near_miss":              len(errors["near_miss"]),
            "fine_tuning_regression": len(errors.get("fine_tuning_regression",[])),
        },
        "calibration": {
            "avg_confidence_when_correct": round(avg_correct_conf, 4),
            "avg_confidence_when_wrong":   round(avg_wrong_conf, 4),
            "calibration_gap":            round(avg_correct_conf - avg_wrong_conf, 4),
        },
        "error_examples": {
            "knowledge_gap":       errors["knowledge_gap"][:3],
            "overconfident_error": errors["overconfident_error"][:3],
            "near_miss":           errors["near_miss"][:3],
        }
    }
    return summary

results = {}

# Mistral analysis
print("\n=== Error Analysis: Mistral-7B SFT ===")
tok_m       = AutoTokenizer.from_pretrained(MISTRAL_MODEL, use_fast=True)
if tok_m.pad_token is None: tok_m.pad_token = tok_m.eos_token
allowed_m   = get_allowed_ids(tok_m)
m_base      = AutoModelForCausalLM.from_pretrained(MISTRAL_MODEL, quantization_config=bnb, device_map="auto")
m_ft        = PeftModel.from_pretrained(m_base, MISTRAL_ADAPTER)
m_ft.eval()
results["Mistral-7B SFT"] = run_analysis("Mistral-7B SFT", m_ft, tok_m, allowed_m, "Mistral")
del m_base, m_ft
torch.cuda.empty_cache()

# LLaMA analysis
print("\n=== Error Analysis: LLaMA-3-8B SFT ===")
tok_l       = AutoTokenizer.from_pretrained(LLAMA_MODEL, use_fast=True)
if tok_l.pad_token is None: tok_l.pad_token = tok_l.eos_token
allowed_l   = get_allowed_ids(tok_l)
l_base      = AutoModelForCausalLM.from_pretrained(LLAMA_MODEL, quantization_config=bnb, device_map="auto")
l_ft        = PeftModel.from_pretrained(l_base, LLAMA_ADAPTER)
l_ft.eval()
results["LLaMA-3-8B SFT"] = run_analysis("LLaMA-3-8B SFT", l_ft, tok_l, allowed_l, "LLaMA")

# Print summary
print("\n\n===== ERROR ANALYSIS SUMMARY =====")
for model_name, r in results.items():
    print(f"\n{model_name}")
    print(f"  Accuracy: {r['accuracy']*100:.1f}%")
    print(f"  Error breakdown:")
    for etype, count in r["error_breakdown"].items():
        pct = count / (r["total"] - r["correct"]) * 100 if (r["total"]-r["correct"]) > 0 else 0
        print(f"    {etype:<30}: {count:>4} ({pct:.1f}% of errors)")
    print(f"  Calibration:")
    print(f"    Avg confidence when correct: {r['calibration']['avg_confidence_when_correct']:.3f}")
    print(f"    Avg confidence when wrong:   {r['calibration']['avg_confidence_when_wrong']:.3f}")
    print(f"    Calibration gap:             {r['calibration']['calibration_gap']:.3f}")

with open(OUTPUT_FILE, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nDetailed results saved to {OUTPUT_FILE}")
