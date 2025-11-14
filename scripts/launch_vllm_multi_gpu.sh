#!/bin/bash
# Launch configurable vLLM instances, one per GPU

# -------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------
MODEL="meta-llama/Llama-3.1-8B-Instruct"
GPU_IDS=(0 1 2 3)
PORTS=(8000 8001 8002 8003)
GPU_MEMORY_UTILIZATION=0.9
MAX_MODEL_LEN=6144
LOG_DIR="logs"
API_ENTRYPOINT="vllm.entrypoints.openai.api_server"
HEALTH_PATH="/v1/models"
CHECK_INTERVAL=3         # seconds between health checks
MAX_ATTEMPTS=180         # total checks per server (~9 minutes)
POST_KILL_WAIT=2         # seconds to wait after terminating old servers
# Leave blank to use model default; set to e.g. 0.7 to override sampling.
TEMPERATURE=""
# -------------------------------------------------------------------------

if [[ ${#GPU_IDS[@]} -ne ${#PORTS[@]} ]]; then
    echo "GPU_IDS and PORTS must have the same number of entries." >&2
    exit 1
fi

NUM_INSTANCES=${#GPU_IDS[@]}
TOTAL_WAIT=$((CHECK_INTERVAL * MAX_ATTEMPTS))
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

mkdir -p "${LOG_DIR}"

# Kill any existing vLLM processes
pkill -f "${API_ENTRYPOINT}" 2>/dev/null || true
sleep "${POST_KILL_WAIT}"

GENERATION_OVERRIDE_ARG=()
if [[ -n "${TEMPERATURE}" ]]; then
    GENERATION_OVERRIDE_ARG=(--override-generation-config
                             "{\"temperature\": ${TEMPERATURE}}")
fi

# Launch one instance per GPU/port pair
for idx in "${!GPU_IDS[@]}"; do
    gpu_id=${GPU_IDS[$idx]}
    port=${PORTS[$idx]}
    log_file="${LOG_DIR}/vllm_gpu${idx}_port${port}_${TIMESTAMP}.log"

    echo "Launching vLLM on GPU ${gpu_id} (port ${port}) -> ${log_file}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" python -m "${API_ENTRYPOINT}" \
        --model "${MODEL}" \
        --port "${port}" \
        --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        "${GENERATION_OVERRIDE_ARG[@]}" \
        > "${log_file}" 2>&1 &
done

echo "Launched ${NUM_INSTANCES} vLLM instance(s) on ports ${PORTS[*]}"
echo "Logs in ${LOG_DIR}/vllm_gpu*_port*_${TIMESTAMP}.log"
echo "Waiting for servers to start..."

for idx in "${!PORTS[@]}"; do
    port=${PORTS[$idx]}
    log_file="${LOG_DIR}/vllm_gpu${idx}_port${port}_${TIMESTAMP}.log"
    attempts=0
    ready=false

    while [[ ${attempts} -lt ${MAX_ATTEMPTS} ]]; do
        if curl -s "http://localhost:${port}${HEALTH_PATH}" > /dev/null 2>&1; then
            ready=true
            break
        fi
        attempts=$((attempts + 1))
        sleep "${CHECK_INTERVAL}"
    done

    if [[ ${ready} == true ]]; then
        echo "✓ Server on port ${port} is ready"
    else
        echo "✗ Server on port ${port} failed to respond after ${TOTAL_WAIT} seconds (check ${log_file})"
    fi
done

echo "All vLLM launch attempts completed."
