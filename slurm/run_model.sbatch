#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=outputs/slurm/%x-%j.out
#SBATCH --error=outputs/slurm/%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"

: "${MODEL_KEY:?set MODEL_KEY}"
: "${CONDITION:?set CONDITION}"
SHARD_SIZE="${SHARD_SIZE:-2000}"

source .venv-gpu/bin/activate
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false
export CUDA_HOME="$PWD/.venv-gpu/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$PWD/.venv-gpu/cuda-link:$CUDA_HOME/lib:${LIBRARY_PATH:-}"
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_LOGGING_LEVEL=INFO

echo "job=${SLURM_JOB_ID} host=$(hostname) model=${MODEL_KEY} condition=${CONDITION} start=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true

wait_gpus_free() {
  local used=0
  for i in $(seq 1 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
    if [ "${used}" -lt 3000 ]; then return 0; fi
    sleep 5
  done
  echo "WARNING: GPU memory still in use after waiting: ${used} MiB"
}

status=0
for M in ${MODEL_KEY}; do
  for C in ${CONDITION}; do
    wait_gpus_free
    echo "--- model=${M} condition=${C} $(date -u +%FT%TZ)"
    python -m finwelfare.inference.runner \
      --model "${M}" --condition "${C}" --shard-size "${SHARD_SIZE}" ${EXTRA_ARGS:-} || status=$?
  done
done

echo "end=$(date -u +%FT%TZ) status=${status}"
exit ${status}
