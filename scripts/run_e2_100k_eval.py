"""
Evaluation script for E2: Mistral-7B QLoRA fine-tuned on 100k MedMCQA
Uses constrained decoding — scores only A/B/C/D token logits (fast & accurate)
"""

import os
import json
import torch
import argparse
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ─────────────────────────────────────────────
# PATHS  (edit if needed)
# ─────────────────────────────────────────────
BASE_MODEL_PATH = "/home/dk/Ayman/medical_qa_thesis/models/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH    = "/home/dk/Ayman/medical_qa_thesis/results/e2_mistral7b_qlora_100k/lora_adapter"
VAL_FILE        = "/home/dk/Ayman/medical_qa_thesis/data/medmcqa_val.jsonl"
OUTPUT_DIR      = "/home/dk/Ayman/medical_qa_thesis/results/e2_mistral7b_qlora_100k"
N_EVAL          = 1000   # set to None to eval entire val set


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_jsonl(path, limit=None):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            data.append(json.loads(line.strip()))
    return data


def get_answer_token_ids(tokenizer):
    """
    Get the single-token IDs for 'A', 'B', 'C', 'D'.
    Mistral tokenizer encodes ' A' and 'A' differently — we try both
    and pick whichever gives a single token.
    """
    answer_ids = {}
    for letter in ["A", "B", "C", "D"]:
        for candidate in [f" {letter}", letter]:
            ids = tokenizer.encode(candidate, add_special_tokens=False)
            if len(ids) == 1:
                answer_ids[letter] = ids[0]
                break
        if letter not in answer_ids:
            raise ValueError(
                f"Could not find a single token for answer choice '{letter}'. "
                f"Check your tokenizer vocabulary."
            )
    return answer_ids


def predict_constrained(model, tokenizer, prompt, answer_token_ids, device):
    """
    Given a prompt string, return the predicted letter (A/B/C/D)
    by comparing logits of the four answer tokens at the final position.
    """
    prompt_with_cue = prompt + "\nAnswer:"
    inputs = tokenizer(
        prompt_with_cue,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # logits shape: (1, seq_len, vocab_size)
    last_logits = outputs.logits[0, -1, :]  # final token position

    scores = {
        letter: last_logits[tok_id].item()
        for letter, tok_id in answer_token_ids.items()
    }
    predicted = max(scores, key=scores.get)
    return predicted, scores


def normalize_answer(ans):
    """Normalize ground-truth answer field to a single uppercase letter."""
    if ans is None:
        return None
    ans = str(ans).strip().upper()
    # Handle formats like 'A', 'A.', '(A)', 'A)'
    for letter in ["A", "B", "C", "D"]:
        if ans.startswith(letter):
            return letter
    return ans  # return as-is if unrecognised


# ─────────────────────────────────────────────
# MAIN EVALUATION LOOP
# ─────────────────────────────────────────────
def run_eval(model, tokenizer, val_data, n, answer_token_ids, device, output_dir):
    subset = val_data[:n] if n is not None else val_data
    print(f"\nEvaluating on {len(subset)} samples...\n")

    correct   = 0
    total     = 0
    skipped   = 0
    per_class = {l: {"correct": 0, "total": 0} for l in ["A", "B", "C", "D"]}
    errors    = []

    for idx, sample in enumerate(tqdm(subset, desc="Evaluating")):
        prompt     = sample.get("prompt", "").strip()
        ground_truth = normalize_answer(sample.get("answer", ""))

        if not prompt or ground_truth not in ["A", "B", "C", "D"]:
            skipped += 1
            continue

        predicted, scores = predict_constrained(
            model, tokenizer, prompt, answer_token_ids, device
        )

        is_correct = predicted == ground_truth
        correct   += int(is_correct)
        total     += 1
        per_class[ground_truth]["total"]   += 1
        per_class[ground_truth]["correct"] += int(is_correct)

        if not is_correct:
            errors.append({
                "index":        idx,
                "prompt":       prompt[:200],   # truncated for readability
                "ground_truth": ground_truth,
                "predicted":    predicted,
                "scores":       scores,
            })

    # ── Results ──────────────────────────────
    accuracy = correct / total if total > 0 else 0.0

    print("\n" + "=" * 50)
    print("  E2 EVALUATION RESULTS — 100k QLoRA Fine-tune")
    print("=" * 50)
    print(f"  Total evaluated : {total}")
    print(f"  Skipped         : {skipped}")
    print(f"  Correct         : {correct}")
    print(f"  Accuracy        : {accuracy * 100:.2f}%")
    print("-" * 50)
    print("  Per-class breakdown:")
    for letter in ["A", "B", "C", "D"]:
        c = per_class[letter]["correct"]
        t = per_class[letter]["total"]
        pct = (c / t * 100) if t > 0 else 0.0
        print(f"    {letter}: {c}/{t}  ({pct:.1f}%)")
    print("=" * 50)

    # ── Save results ─────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "eval_results.json")
    results_payload = {
        "model":          "e2_mistral7b_qlora_100k",
        "total_evaluated": total,
        "skipped":        skipped,
        "correct":        correct,
        "accuracy":       round(accuracy * 100, 4),
        "per_class":      per_class,
    }
    with open(results_path, "w") as f:
        json.dump(results_payload, f, indent=2)
    print(f"\n  Results saved to: {results_path}")

    # Save first 100 errors for error analysis
    errors_path = os.path.join(output_dir, "eval_errors.json")
    with open(errors_path, "w") as f:
        json.dump(errors[:100], f, indent=2)
    print(f"  Error samples  saved to: {errors_path}\n")

    return results_payload


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default=BASE_MODEL_PATH)
    parser.add_argument("--adapter",    default=ADAPTER_PATH)
    parser.add_argument("--val_file",   default=VAL_FILE)
    parser.add_argument("--n_eval",     type=int, default=N_EVAL)
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Load data ────────────────────────────
    print(f"\nLoading val data from: {args.val_file}")
    val_data = load_jsonl(args.val_file, limit=args.n_eval)
    print(f"Loaded {len(val_data)} samples")

    # ── Load tokenizer ───────────────────────
    print(f"\nLoading tokenizer from: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Resolve answer token IDs ─────────────
    answer_token_ids = get_answer_token_ids(tokenizer)
    print(f"Answer token IDs: { {k: v for k, v in answer_token_ids.items()} }")

    # ── Load base model in 4-bit ─────────────
    print(f"\nLoading base model in 4-bit from: {args.base_model}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # ── Load LoRA adapter ────────────────────
    print(f"\nLoading LoRA adapter from: {args.adapter}")
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.eval()

    # ── Run eval ─────────────────────────────
    run_eval(
        model, tokenizer, val_data,
        n=args.n_eval,
        answer_token_ids=answer_token_ids,
        device=device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
