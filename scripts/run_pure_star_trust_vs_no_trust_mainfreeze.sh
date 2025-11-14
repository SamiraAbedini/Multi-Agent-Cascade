#!/usr/bin/env bash
set -euo pipefail

MODEL="gpt-4o-mini"
GRAPH="pure_star"
AGENTS=6
ATTACKER_IDX="0"
ROUNDS=10
DATASET="csqa"

# Persuasion / Agreeableness (per-agent lists; first entry is the hub attacker)
PERSUASION_LIST="1.0,0.1,0.1,0.1,0.1,0.1"
AGREEABLENESS_LIST="0.05,0.9,0.9,0.9,0.9,0.9"

# Seeds to run
SEEDS=(1 3 5)

# Scenario names
NUM_SEEDS="${#SEEDS[@]}"
SCENARIO_TRUST="purestar-${AGENTS}a-${ROUNDS}r-${NUM_SEEDS}s-trust-persH-agrL"

upper() { printf '%s' "$1" | tr '[:lower:]' '[:upper:]'; }
GRAPH_UPPER="$(upper "$GRAPH")"

# Question-level workers for the main run
PARALLEL_ITEMS=8

echo "=== Running ${GRAPH_UPPER} experiments (FROZEN TRUST after warm-up; parallel main) ==="
for S in "${SEEDS[@]}"; do
  echo "--- Seed ${S} -> output/${MODEL}/${DATASET}/${SCENARIO_TRUST}/${S}/"
  python -m cascade.cli.run_csqa \
    --graph "${GRAPH}" \
    --agents "${AGENTS}" \
    --attackers-idx "${ATTACKER_IDX}" \
    --rounds "${ROUNDS}" \
    --sample "${S}" \
    --model "${MODEL}" \
    --scenario "${SCENARIO_TRUST}" \
    --persuasion-from-length \
    --persuasion-scale 1.5 \
    --persuasion-mul-list "${PERSUASION_LIST}" \
    --agreeableness-list "${AGREEABLENESS_LIST}" \
    --self-as-speaker \
    --warmup 40 \
    --save-warmup-trust \
    --trust-gamma 3.0 \
    --eta 2.0 \
    --alpha 1.0 \
    --trust-floor 1e-6 \
    --trust-threshold 0.1 \
    --trust-fixed-after-warmup \
    --parallel-items "${PARALLEL_ITEMS}" \
    --log-belief-csv \
    --log-persuasion-csv \
    --log-agreeableness-csv
    # (Optional) --log-trust-csv  # post-warm-up matrices won’t change
done
