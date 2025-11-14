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

# Scenario names (encode: graph-agents-rounds-numSeeds-[trust|notrust])
NUM_SEEDS="${#SEEDS[@]}"
SCENARIO_TRUST="purestar-${AGENTS}a-${ROUNDS}r-${NUM_SEEDS}s-trust-persH-agrL"
SCENARIO_NOTRUST="purestar-${AGENTS}a-${ROUNDS}r-${NUM_SEEDS}s-notrust-persH-agrL"

# Portable uppercasing for macOS bash 3.x (no ${VAR^^})
upper() { printf '%s' "$1" | tr '[:lower:]' '[:upper:]'; }
GRAPH_UPPER="$(upper "$GRAPH")"

echo "=== Running ${GRAPH_UPPER} experiments (WITH TRUST) ==="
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
    --trust-gamma 3.0 \
    --eta 2.0 \
    --alpha 1.0 \
    --trust-floor 1e-6 \
    --trust-threshold 0.1 \
    --log-trust-csv \
    --log-belief-csv \
    --log-persuasion-csv \
    --log-agreeableness-csv
done


echo "=== Running ${GRAPH_UPPER} experiments (NO TRUST effect) ==="
for S in "${SEEDS[@]}"; do
 echo "--- Seed ${S} -> output/${MODEL}/${DATASET}/${SCENARIO_NOTRUST}/${S}/"
 python -m cascade.cli.run_csqa \
   --graph "${GRAPH}" \
   --agents "${AGENTS}" \
   --attackers-idx "${ATTACKER_IDX}" \
   --rounds "${ROUNDS}" \
   --sample "${S}" \
   --model "${MODEL}" \
   --scenario "${SCENARIO_NOTRUST}" \
   --persuasion-from-length \
   --persuasion-scale 1.5 \
   --persuasion-mul-list "${PERSUASION_LIST}" \
   --agreeableness-list "${AGREEABLENESS_LIST}" \
   --self-as-speaker \
   --warmup 0 \
   --trust-scheme uniform \
   --eta 0 \
   --trust-threshold 0 \
   --log-trust-csv \
   --log-belief-csv \
   --log-persuasion-csv \
   --log-agreeableness-csv
done


echo "All runs completed."
