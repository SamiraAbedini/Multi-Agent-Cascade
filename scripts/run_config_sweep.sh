#!/usr/bin/env bash

# Generic runner for CSQA sweep configs with pre-launched vLLM servers.
# Usage:
#   ./scripts/run_config_sweep.sh <config-path> [-- extra overrides]
#   GPUS=0,1 PORTS=8000,8001 ./scripts/run_config_sweep.sh configs/complete_runs.yaml -- --model meta-llama/Llama-3.1-70B-Instruct
#
# GPUS and PORTS should be comma-separated lists of equal length. Defaults use four slots.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config-path> [-- extra overrides]" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MASTER_CONFIG="$1"
shift || true

if [[ -z "${MLFLOW_TRACKING_URI:-}" ]]; then
  DEFAULT_DB_PATH="${ROOT_DIR}/mlruns.db"
  mkdir -p "$(dirname "${DEFAULT_DB_PATH}")"
  export MLFLOW_TRACKING_URI="sqlite:///${DEFAULT_DB_PATH}"
  echo "[INFO] MLFLOW_TRACKING_URI not set; defaulting to ${MLFLOW_TRACKING_URI}"
fi
if [[ -n "${MLFLOW_EXPERIMENT_ID:-}" && -z "${KEEP_MLFLOW_EXPERIMENT_ID:-}" ]]; then
  echo "[WARN] Unsetting provided MLFLOW_EXPERIMENT_ID=${MLFLOW_EXPERIMENT_ID} (set KEEP_MLFLOW_EXPERIMENT_ID=1 to keep it)."
  unset MLFLOW_EXPERIMENT_ID
fi

EXTRA_ARGS=()
if [[ $# -gt 0 ]]; then
  if [[ "$1" == "--" ]]; then
    shift
  fi
  EXTRA_ARGS=("$@")
fi

if [[ ! -f "${MASTER_CONFIG}" ]]; then
  echo "[ERROR] Config file not found: ${MASTER_CONFIG}" >&2
  exit 1
fi

GPUS_CSV="${GPUS:-0,1,2,3}"
PORTS_CSV="${PORTS:-8000,8001,8002,8003}"

IFS=',' read -ra GPUS_ARR <<< "${GPUS_CSV}"
IFS=',' read -ra PORTS_ARR <<< "${PORTS_CSV}"

if [[ ${#GPUS_ARR[@]} -eq 0 ]]; then
  echo "[ERROR] No GPUs specified (GPUS env var)." >&2
  exit 1
fi

if [[ ${#GPUS_ARR[@]} -ne ${#PORTS_ARR[@]} ]]; then
  echo "[ERROR] GPUS (${#GPUS_ARR[@]}) and PORTS (${#PORTS_ARR[@]}) must match." >&2
  exit 1
fi

NUM_SLOTS=${#GPUS_ARR[@]}

TMP_DIR="$(mktemp -d)"
split_configs=()
while IFS= read -r path; do
  [[ -n "${path}" ]] && split_configs+=("${path}")
done < <(python - <<'PY' "${MASTER_CONFIG}" "${TMP_DIR}" "${NUM_SLOTS}"
import math
import pathlib
import sys
import yaml

master_path = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
requested_parts = int(sys.argv[3])

payload = yaml.safe_load(master_path.read_text())
runs = payload.get("configs", [])
defaults = dict(payload.get("defaults") or {})
defaults["auto_launch_vllm"] = False

total = len(runs)

if total == 0:
    actual_parts = 1
else:
    actual_parts = min(requested_parts, total)

per = math.ceil(total / actual_parts) if total else 0

for idx in range(actual_parts):
    shard = dict(payload)
    shard["defaults"] = dict(defaults)
    start = idx * per
    end = (idx + 1) * per if total else 0
    shard_runs = runs[start:end]
    shard["configs"] = shard_runs
    out_path = out_dir / f"shard_{idx}.yaml"
    out_path.write_text(yaml.safe_dump(shard, sort_keys=False))
    print(out_path)
PY)

NUM_SHARDS=${#split_configs[@]}

if [[ ${NUM_SHARDS} -eq 0 ]]; then
  echo "[ERROR] Failed to split config file." >&2
  rm -rf "${TMP_DIR}"
  exit 1
fi

if [[ ${NUM_SHARDS} -gt ${NUM_SLOTS} ]]; then
  echo "[ERROR] Generated ${NUM_SHARDS} shards but only ${NUM_SLOTS} GPU slots available." >&2
  rm -rf "${TMP_DIR}"
  exit 1
fi

GPUS_ARR=("${GPUS_ARR[@]:0:${NUM_SHARDS}}")
PORTS_ARR=("${PORTS_ARR[@]:0:${NUM_SHARDS}}")

echo "[INFO] Running ${NUM_SHARDS} shard(s) using GPUs ${GPUS_ARR[*]} and ports ${PORTS_ARR[*]}"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  echo "[INFO] Forwarding extra CLI overrides: ${EXTRA_ARGS[*]}"
fi

run_config() {
  local gpu="$1"
  local cfg="$2"
  local port="$3"

  echo "[INFO] Launching ${cfg} on GPU ${gpu} (port ${port})"
  local cmd=(python -m cascade.cli.run_csqa
             --config "${cfg}"
             --vllm-url "http://localhost:${port}/v1")
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    cmd+=("${EXTRA_ARGS[@]}")
  fi
  CUDA_VISIBLE_DEVICES="${gpu}" "${cmd[@]}"
}

pids=()
for idx in "${!split_configs[@]}"; do
  run_config "${GPUS_ARR[idx]}" "${split_configs[idx]}" "${PORTS_ARR[idx]}" &
  pids+=($!)
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

if [[ ${status} -eq 0 ]]; then
  echo "[INFO] All experiments completed successfully."
else
  echo "[WARN] One or more experiments exited with an error."
fi

rm -rf "${TMP_DIR}"
