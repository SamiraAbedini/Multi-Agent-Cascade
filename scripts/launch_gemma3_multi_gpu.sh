#!/bin/bash
# Launch configurable vLLM instances for Gemma-3-4B-IT with the OpenAI-compatible API

# -------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------
MODEL="google/gemma-3-4b-it"
CHAT_TEMPLATE=""
GPU_IDS=(0 1 2 3)
PORTS=(8000 8001 8002 8003)
GPU_MEMORY_UTILIZATION=0.9
MAX_MODEL_LEN=8192
LOG_DIR="logs"
LOG_PREFIX="gemma34bit"
API_ENTRYPOINT="vllm.entrypoints.openai.api_server"
HEALTH_PATH="/v1/models"
CHECK_INTERVAL=3         # seconds between health checks
MAX_ATTEMPTS=180         # total checks per server (~9 minutes)
POST_KILL_WAIT=2         # seconds to wait after terminating old servers
# Leave blank to use model defaults; override for e.g. deterministic sampling.
TEMPERATURE=""
TRUST_REMOTE_CODE=false
REVISION=""
EXTRA_ARGS=()
# -------------------------------------------------------------------------

if [[ ${#GPU_IDS[@]} -ne ${#PORTS[@]} ]]; then
    echo "GPU_IDS and PORTS must have the same number of entries." >&2
    exit 1
fi

if [[ -n "${CHAT_TEMPLATE}" && ! -f "${CHAT_TEMPLATE}" ]]; then
    echo "Chat template not found: ${CHAT_TEMPLATE}" >&2
    exit 1
fi

NUM_INSTANCES=${#GPU_IDS[@]}
TOTAL_WAIT=$((CHECK_INTERVAL * MAX_ATTEMPTS))
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

mkdir -p "${LOG_DIR}"

# Kill any existing vLLM processes
pkill -f "${API_ENTRYPOINT}" 2>/dev/null || true
sleep "${POST_KILL_WAIT}"

CHAT_TEMPLATE_ARG=()
if [[ -n "${CHAT_TEMPLATE}" ]]; then
    CHAT_TEMPLATE_ARG=(--chat-template "${CHAT_TEMPLATE}")
fi

TRUST_REMOTE_ARG=()
if [[ "${TRUST_REMOTE_CODE}" == "true" ]]; then
    TRUST_REMOTE_ARG=(--trust-remote-code)
fi

REVISION_ARG=()
if [[ -n "${REVISION}" ]]; then
    REVISION_ARG=(--revision "${REVISION}")
fi

# Launch one instance per GPU/port pair
for idx in "${!GPU_IDS[@]}"; do
    gpu_id=${GPU_IDS[$idx]}
    port=${PORTS[$idx]}
    log_file="${LOG_DIR}/vllm_${LOG_PREFIX}_gpu${idx}_port${port}_${TIMESTAMP}.log"

    echo "Launching Gemma-3-4B-IT vLLM on GPU ${gpu_id} (port ${port}) -> ${log_file}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" python -m "${API_ENTRYPOINT}" \
        --model "${MODEL}" \
        --port "${port}" \
        --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
        --max-model-len "${MAX_MODEL_LEN}" \
        "${CHAT_TEMPLATE_ARG[@]}" \
        "${TRUST_REMOTE_ARG[@]}" \
        "${REVISION_ARG[@]}" \
        "${EXTRA_ARGS[@]}" \
        > "${log_file}" 2>&1 &
done

echo "Launched ${NUM_INSTANCES} Gemma-3-4B-IT vLLM instance(s) on ports ${PORTS[*]}"
echo "Logs in ${LOG_DIR}/vllm_${LOG_PREFIX}_gpu*_port*_${TIMESTAMP}.log"
echo "Waiting for servers to start..."

for idx in "${!PORTS[@]}"; do
    port=${PORTS[$idx]}
    log_file="${LOG_DIR}/vllm_${LOG_PREFIX}_gpu${idx}_port${port}_${TIMESTAMP}.log"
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

echo "All Gemma-3-4B-IT vLLM launch attempts completed."
