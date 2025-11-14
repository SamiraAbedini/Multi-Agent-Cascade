#!/usr/bin/env bash

# Run the full pure/pure-star CSQA sweep in parallel using pre-launched vLLM servers.
# Usage: ./scripts/run_pure_star_sweep.sh [configs/star_runs.yaml]

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# Master config containing every scenario (defaults + configs list)
MASTER_CONFIG="${1:-configs/star_runs.yaml}"

# GPUs/ports to use (adjust if you have different availability)
GPUS=(0 1 2 3)
PORTS=(8000 8001 8002 8003)

if [[ ${#GPUS[@]} -ne ${#PORTS[@]} ]]; then
  echo "[ERROR] GPUS and PORTS arrays must have equal length." >&2
  exit 1
fi

# Split master YAML into per-GPU shards (temporary files)
TMP_DIR="$(mktemp -d)"
split_configs=()
while read -r path; do
  split_configs+=("$path")
done < <(python - <<'PY' "${MASTER_CONFIG}" "${TMP_DIR}" "${#GPUS[@]}"
import math
import pathlib
import sys
import yaml

master_path = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])
parts = int(sys.argv[3])

payload = yaml.safe_load(master_path.read_text())
runs = payload.get("configs", [])
defaults = dict(payload.get("defaults") or {})
defaults["auto_launch_vllm"] = False
total = len(runs)
per = math.ceil(total / parts) if parts else total

for idx in range(parts):
    shard = dict(payload)
    shard["defaults"] = dict(defaults)
    shard_runs = runs[idx * per : (idx + 1) * per]
    shard["configs"] = shard_runs
    out_path = out_dir / f"shard_{idx}.yaml"
    out_path.write_text(yaml.safe_dump(shard, sort_keys=False))
    print(out_path)
PY)

if [[ ${#split_configs[@]} -ne ${#GPUS[@]} ]]; then
  echo "[ERROR] Expected ${#GPUS[@]} shards, got ${#split_configs[@]}." >&2
  exit 1
fi

run_config() {
  local gpu="$1"
  local cfg="$2"
  local port="$3"

  echo "[INFO] Launching ${cfg} on GPU ${gpu} (port ${port})"
  CUDA_VISIBLE_DEVICES="${gpu}" \
    python -m cascade.cli.run_csqa \
      --config "${cfg}" \
      --vllm-url "http://localhost:${port}/v1"
}

if [[ ${#GPUS[@]} -ne ${#split_configs[@]} || ${#PORTS[@]} -ne ${#split_configs[@]} ]]; then
  echo "[ERROR] CONFIG count and GPU/PORT arrays differ." >&2
  exit 1
fi

pids=()
for idx in "${!split_configs[@]}"; do
  run_config "${GPUS[idx]}" "${split_configs[idx]}" "${PORTS[idx]}" &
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

# Cleanup temp shard files
rm -rf "${TMP_DIR}"
