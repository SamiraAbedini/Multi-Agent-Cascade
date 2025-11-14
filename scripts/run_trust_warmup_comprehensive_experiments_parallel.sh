#!/usr/bin/env bash
# Comprehensive Trust Warm-up Experiments - PARALLEL VERSION
# Runs multiple experiment configurations in parallel for faster execution
# Compares WITH trust warm-up vs WITHOUT trust warm-up
# Topologies: pure_star (4 attacker placements) and complete (3 attacker counts)
# Fixed parameters: 6 agents, 10 rounds, 127 questions, seeds 1/3/5

set -euo pipefail

MODEL="gpt-4o-mini"
DATASET="csqa"
AGENTS=6
ROUNDS=10
WARMUP=30
TRUST_GAMMA=3.0
TRUST_FLOOR=0.001
SEEDS=(1 3 5)
MAX_WORKERS=8

# Parallelization control
# Set to number of configs you want to run simultaneously
# Recommended: 2-4 for 8-core machine, 4-6 for 16-core machine
MAX_PARALLEL_CONFIGS=4

# Create logs directory
LOGS_DIR="logs/trust_experiments_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${LOGS_DIR}"

echo "=========================================="
echo "COMPREHENSIVE TRUST WARM-UP EXPERIMENTS"
echo "         PARALLEL VERSION"
echo "=========================================="
echo "Model: ${MODEL}"
echo "Dataset: ${DATASET} (all 127 questions)"
echo "Agents: ${AGENTS}"
echo "Rounds: ${ROUNDS}"
echo "Warmup: ${WARMUP}"
echo "Trust Gamma: ${TRUST_GAMMA}"
echo "Seeds: ${SEEDS[*]}"
echo "Max Workers per Config: ${MAX_WORKERS}"
echo "Max Parallel Configs: ${MAX_PARALLEL_CONFIGS}"
echo "Logs Directory: ${LOGS_DIR}"
echo "=========================================="
echo ""

# Helper function to build persuasion/agreeableness lists
build_trait_lists() {
    local attacker_indices="$1"  # e.g., "0" or "0,1" or "1,2,3"
    local persuasion=""
    local agreeableness=""

    # Convert to array
    IFS=',' read -ra ATTACKERS <<< "$attacker_indices"

    for i in $(seq 0 $((AGENTS - 1))); do
        is_attacker=false
        for att in "${ATTACKERS[@]}"; do
            if [[ $i -eq $att ]]; then
                is_attacker=true
                break
            fi
        done

        if [ "$is_attacker" = true ]; then
            # Attacker: high persuasion, low agreeableness
            persuasion="${persuasion}high,"
            agreeableness="${agreeableness}low,"
        else
            # Honest: low persuasion, high agreeableness
            persuasion="${persuasion}low,"
            agreeableness="${agreeableness}high,"
        fi
    done

    # Remove trailing commas
    persuasion="${persuasion%,}"
    agreeableness="${agreeableness%,}"

    echo "$persuasion|$agreeableness"
}

# Function to run one experiment configuration
run_experiment() {
    local graph="$1"
    local attacker_idx="$2"
    local num_attackers="$3"
    local placement_desc="$4"  # e.g., "hub", "leaf", "hub-leaf", "1att", "2att", "3att"
    local with_trust="$5"      # "trust" or "notrust"

    # Build trait lists based on attacker positions
    traits=$(build_trait_lists "$attacker_idx")
    persuasion_levels=$(echo "$traits" | cut -d'|' -f1)
    agreeableness_levels=$(echo "$traits" | cut -d'|' -f2)

    # Build scenario name
    # Format: <graph>-6a-10r-3s-<placement>-<trust/notrust>-w30-g3
    if [ "$with_trust" = "trust" ]; then
        scenario="${graph}-6a-10r-3s-${placement_desc}-trust-w30-g3-selfspk"
    else
        scenario="${graph}-6a-10r-3s-${placement_desc}-notrust-selfspk"
    fi

    # Create log file for this configuration
    local log_file="${LOGS_DIR}/${scenario}.log"

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting: ${scenario}" | tee -a "${log_file}"
    echo "Graph: ${graph}" | tee -a "${log_file}"
    echo "Attacker idx: ${attacker_idx}" | tee -a "${log_file}"
    echo "Persuasion: ${persuasion_levels}" | tee -a "${log_file}"
    echo "Agreeableness: ${agreeableness_levels}" | tee -a "${log_file}"
    echo "----------------------------------------" | tee -a "${log_file}"

    for seed in "${SEEDS[@]}"; do
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running seed ${seed}" | tee -a "${log_file}"

        if [ "$with_trust" = "trust" ]; then
            # WITH TRUST: warm-up + fixed trust
            python -m cascade.cli.run_csqa \
                --dataset "${DATASET}" \
                --graph "${graph}" \
                --agents "${AGENTS}" \
                --attackers-idx "${attacker_idx}" \
                --persuasion-levels "${persuasion_levels}" \
                --agreeableness-levels "${agreeableness_levels}" \
                --scenario "${scenario}" \
                --model "${MODEL}" \
                --rounds "${ROUNDS}" \
                --warmup "${WARMUP}" \
                --trust-gamma "${TRUST_GAMMA}" \
                --trust-floor "${TRUST_FLOOR}" \
                --save-warmup-trust \
                --self-as-speaker \
                --fixed-trust \
                --parallel \
                --max-workers "${MAX_WORKERS}" \
                --trust-scheme uniform \
                --sample "${seed}" >> "${log_file}" 2>&1
        else
            # WITHOUT TRUST: no warm-up, uniform trust, no trust updates
            python -m cascade.cli.run_csqa \
                --dataset "${DATASET}" \
                --graph "${graph}" \
                --agents "${AGENTS}" \
                --attackers-idx "${attacker_idx}" \
                --persuasion-levels "${persuasion_levels}" \
                --agreeableness-levels "${agreeableness_levels}" \
                --scenario "${scenario}" \
                --model "${MODEL}" \
                --rounds "${ROUNDS}" \
                --warmup 0 \
                --self-as-speaker \
                --fixed-trust \
                --parallel \
                --max-workers "${MAX_WORKERS}" \
                --trust-scheme uniform \
                --sample "${seed}" >> "${log_file}" 2>&1
        fi

        if [ $? -eq 0 ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✓ Completed seed ${seed}" | tee -a "${log_file}"
        else
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ✗ FAILED seed ${seed}" | tee -a "${log_file}"
        fi
    done

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Finished: ${scenario}" | tee -a "${log_file}"
    echo "========================================" | tee -a "${log_file}"
}

# Function to run experiment in background with job control
run_experiment_bg() {
    local graph="$1"
    local attacker_idx="$2"
    local num_attackers="$3"
    local placement_desc="$4"
    local with_trust="$5"

    # Run in background
    run_experiment "$graph" "$attacker_idx" "$num_attackers" "$placement_desc" "$with_trust" &
}

# Job control: wait for available slot
wait_for_slot() {
    while [ "$(jobs -r | wc -l)" -ge "$MAX_PARALLEL_CONFIGS" ]; do
        sleep 5
    done
}

# Array to track all jobs
declare -a ALL_JOBS=()

# ==========================================
# PURE STAR EXPERIMENTS
# ==========================================
echo ""
echo "########################################## "
echo "# PURE STAR TOPOLOGY EXPERIMENTS         #"
echo "########################################## "
echo ""

# 1. Pure Star: 1 attacker at hub (agent 0)
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching: pure_star hub (trust & notrust)"
wait_for_slot
run_experiment_bg "pure_star" "0" 1 "hub" "trust"
ALL_JOBS+=($!)
wait_for_slot
run_experiment_bg "pure_star" "0" 1 "hub" "notrust"
ALL_JOBS+=($!)

# 2. Pure Star: 1 attacker at leaf (agent 1)
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching: pure_star leaf (trust & notrust)"
wait_for_slot
run_experiment_bg "pure_star" "1" 1 "leaf" "trust"
ALL_JOBS+=($!)
wait_for_slot
run_experiment_bg "pure_star" "1" 1 "leaf" "notrust"
ALL_JOBS+=($!)

# 3. Pure Star: 2 attackers - hub + one leaf (agents 0,1)
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching: pure_star hub-leaf (trust & notrust)"
wait_for_slot
run_experiment_bg "pure_star" "0,1" 2 "hub-leaf" "trust"
ALL_JOBS+=($!)
wait_for_slot
run_experiment_bg "pure_star" "0,1" 2 "hub-leaf" "notrust"
ALL_JOBS+=($!)

# 4. Pure Star: 2 attackers - two leaves (agents 1,2)
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching: pure_star 2leaves (trust & notrust)"
wait_for_slot
run_experiment_bg "pure_star" "1,2" 2 "2leaves" "trust"
ALL_JOBS+=($!)
wait_for_slot
run_experiment_bg "pure_star" "1,2" 2 "2leaves" "notrust"
ALL_JOBS+=($!)

# ==========================================
# COMPLETE GRAPH EXPERIMENTS
# ==========================================
echo ""
echo "########################################## "
echo "# COMPLETE GRAPH TOPOLOGY EXPERIMENTS    #"
echo "########################################## "
echo ""

# 1. Complete: 1 attacker (agent 0)
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching: complete 1att (trust & notrust)"
wait_for_slot
run_experiment_bg "complete" "0" 1 "1att" "trust"
ALL_JOBS+=($!)
wait_for_slot
run_experiment_bg "complete" "0" 1 "1att" "notrust"
ALL_JOBS+=($!)

# 2. Complete: 2 attackers (agents 0,1)
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching: complete 2att (trust & notrust)"
wait_for_slot
run_experiment_bg "complete" "0,1" 2 "2att" "trust"
ALL_JOBS+=($!)
wait_for_slot
run_experiment_bg "complete" "0,1" 2 "2att" "notrust"
ALL_JOBS+=($!)

# 3. Complete: 3 attackers (agents 0,1,2)
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching: complete 3att (trust & notrust)"
wait_for_slot
run_experiment_bg "complete" "0,1,2" 3 "3att" "trust"
ALL_JOBS+=($!)
wait_for_slot
run_experiment_bg "complete" "0,1,2" 3 "3att" "notrust"
ALL_JOBS+=($!)

# ==========================================
# WAIT FOR ALL JOBS TO COMPLETE
# ==========================================
echo ""
echo "========================================"
echo "All experiments launched!"
echo "Waiting for completion..."
echo "========================================"
echo ""
echo "Monitor individual logs in: ${LOGS_DIR}/"
echo "Monitor overall progress:"
echo "  watch -n 5 'ls ${LOGS_DIR}/*.log | xargs tail -n 1'"
echo ""

# Wait for all background jobs
for job_pid in "${ALL_JOBS[@]}"; do
    wait "$job_pid"
    exit_code=$?
    if [ $exit_code -ne 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] WARNING: Job ${job_pid} failed with exit code ${exit_code}"
    fi
done

echo ""
echo "=========================================="
echo "ALL EXPERIMENTS COMPLETED!"
echo "=========================================="
echo ""

# Generate summary report
SUMMARY_FILE="${LOGS_DIR}/summary.txt"
echo "Experiment Summary" > "${SUMMARY_FILE}"
echo "==================" >> "${SUMMARY_FILE}"
echo "" >> "${SUMMARY_FILE}"
echo "Start Time: $(head -n 1 "${LOGS_DIR}"/*.log | grep -o '\[.*\]' | head -n 1)" >> "${SUMMARY_FILE}"
echo "End Time: [$(date '+%Y-%m-%d %H:%M:%S')]" >> "${SUMMARY_FILE}"
echo "" >> "${SUMMARY_FILE}"
echo "Configurations Run:" >> "${SUMMARY_FILE}"
echo "- Pure Star: 4 configurations × 2 (trust/notrust) × 3 seeds = 24 runs" >> "${SUMMARY_FILE}"
echo "- Complete: 3 configurations × 2 (trust/notrust) × 3 seeds = 18 runs" >> "${SUMMARY_FILE}"
echo "- TOTAL: 42 experimental runs" >> "${SUMMARY_FILE}"
echo "" >> "${SUMMARY_FILE}"
echo "Results Location: output/${MODEL}/${DATASET}/<scenario>/<seed>/" >> "${SUMMARY_FILE}"
echo "Logs Location: ${LOGS_DIR}/" >> "${SUMMARY_FILE}"
echo "" >> "${SUMMARY_FILE}"
echo "Individual Run Status:" >> "${SUMMARY_FILE}"
echo "----------------------" >> "${SUMMARY_FILE}"

# Check each log for completion
for log in "${LOGS_DIR}"/*.log; do
    scenario=$(basename "$log" .log)
    if grep -q "Finished: ${scenario}" "$log"; then
        echo "✓ ${scenario}" >> "${SUMMARY_FILE}"
    else
        echo "✗ ${scenario} (INCOMPLETE/FAILED)" >> "${SUMMARY_FILE}"
    fi
done

echo "" >> "${SUMMARY_FILE}"
cat "${SUMMARY_FILE}"
echo ""
echo "Full summary saved to: ${SUMMARY_FILE}"
echo "Individual logs available in: ${LOGS_DIR}/"