#!/bin/bash
# run_seed_study.sh
# -----------------
# Runs SFT training + evaluation for 10 different random seeds.
# Each seed: trains (~2-3 hrs) then evaluates (~2 hrs) = ~5 hrs per seed.
# Total runtime: ~50 hours  →  run overnight for several nights, or
# run seeds one at a time during the day.
#
# Usage:
#   chmod +x scripts/run_seed_study.sh
#   ./scripts/run_seed_study.sh
#
# To run a single seed manually:
#   python scripts/train_sft_seed.py --seed 42
#   python scripts/eval_sft_seed.py  --seed 42

cd /home/dk/Ayman/medical_qa_thesis
conda activate medqa

SEEDS=(42 123 456 789 1024 2024 3090 7777 9999 1111)
RESULTS_FILE="results/seed_study/seed_results.txt"

mkdir -p results/seed_study

echo "========================================"
echo "  Seed Stability Study — 10 seeds"
echo "  Seeds: ${SEEDS[*]}"
echo "========================================"

# Write header to results file if it does not exist
if [ ! -f "$RESULTS_FILE" ]; then
    echo "# Seed Stability Study — SFT 30k on MedMCQA val (n=1000)" > "$RESULTS_FILE"
    echo "# seed   accuracy   percentage" >> "$RESULTS_FILE"
    echo "# ----------------------------------------" >> "$RESULTS_FILE"
fi

for SEED in "${SEEDS[@]}"; do
    ADAPTER="results/seed_study/seed_${SEED}/lora_adapter"

    # Skip training if adapter already exists
    if [ -d "$ADAPTER" ]; then
        echo ""
        echo ">>> Seed $SEED: adapter already exists — skipping training"
    else
        echo ""
        echo "========================================"
        echo ">>> Seed $SEED: TRAINING"
        echo "========================================"
        python scripts/train_sft_seed.py --seed $SEED
        if [ $? -ne 0 ]; then
            echo "ERROR: Training failed for seed $SEED — stopping."
            exit 1
        fi
    fi

    # Skip eval if result already in file
    if grep -q "seed_\s*$SEED" "$RESULTS_FILE" 2>/dev/null; then
        echo ">>> Seed $SEED: result already in $RESULTS_FILE — skipping eval"
    else
        echo ""
        echo "========================================"
        echo ">>> Seed $SEED: EVALUATING"
        echo "========================================"
        python scripts/eval_sft_seed.py --seed $SEED
        if [ $? -ne 0 ]; then
            echo "ERROR: Eval failed for seed $SEED — stopping."
            exit 1
        fi
    fi

    echo ""
    echo ">>> Seed $SEED complete. Current results:"
    cat "$RESULTS_FILE"
    echo ""
done

echo ""
echo "========================================"
echo "  ALL SEEDS COMPLETE"
echo "========================================"
echo ""
echo "Results saved to: $RESULTS_FILE"
echo ""
cat "$RESULTS_FILE"

# Compute mean and std using Python
python3 -c "
import re, numpy as np
results = []
with open('$RESULTS_FILE') as f:
    for line in f:
        if line.startswith('#') or not line.strip(): continue
        m = re.search(r'(\d+\.\d+)%', line)
        if m: results.append(float(m.group(1)))
if results:
    print(f'')
    print(f'  N runs : {len(results)}')
    print(f'  Values : {results}')
    print(f'  Mean   : {np.mean(results):.2f}%')
    print(f'  Std    : {np.std(results):.2f}%')
    print(f'  Min    : {np.min(results):.2f}%')
    print(f'  Max    : {np.max(results):.2f}%')
    print(f'  Range  : {np.max(results)-np.min(results):.2f}pp')
    print(f'')
    print(f'  THESIS REPORT: {np.mean(results):.1f}% +/- {np.std(results):.1f}%')
"
