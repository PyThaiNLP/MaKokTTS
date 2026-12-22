#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU training launcher for Qwen3-Thai-Em (bf16 DDP)
# Usage:
#   ./scripts/run_train.sh [NUM_GPUS] [TRAIN_JSONL] [OUTPUT_DIR] [SHOWCASE_REF_WAV]

NUM_GPUS="${1:-2}"
TRAIN_JSONL="${2:-data/qwen3_codes/train_with_codes.jsonl}"
OUTPUT_DIR="${3:-models/qwen3_thai_em}"
SHOWCASE_REF="${4:-}"

mkdir -p logs "${OUTPUT_DIR}"
LOG_FILE="logs/train_$(date +%Y%m%d_%H%M%S).log"

export PYTHONUNBUFFERED=1

EXTRA_ARGS=()
if [[ -n "${SHOWCASE_REF}" ]]; then
  EXTRA_ARGS+=(--showcase-ref-audio "${SHOWCASE_REF}")
fi

echo "============================================================" | tee -a "${LOG_FILE}"
echo "[$(date -Is)] Launching Qwen3-Thai-Em SFT (${NUM_GPUS} GPUs, bf16 DDP)" | tee -a "${LOG_FILE}"
echo "  Train JSONL : ${TRAIN_JSONL}" | tee -a "${LOG_FILE}"
echo "  Output Dir  : ${OUTPUT_DIR}" | tee -a "${LOG_FILE}"
echo "============================================================" | tee -a "${LOG_FILE}"

python3 -m accelerate.commands.accelerate_cli launch \
  --num_processes "${NUM_GPUS}" \
  --mixed_precision bf16 \
  scripts/06_train.py \
  --init-model "Qwen/Qwen3-TTS-12Hz-0.6B-Base" \
  --train-jsonl "${TRAIN_JSONL}" \
  --output-dir "${OUTPUT_DIR}" \
  --batch-size 8 \
  --grad-accum 2 \
  --lr 5e-5 \
  --num-epochs 6 \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee -a "${LOG_FILE}"

echo "[$(date -Is)] Training complete -> ${OUTPUT_DIR}" | tee -a "${LOG_FILE}"
