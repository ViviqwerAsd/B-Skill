#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the Qwen2.5-7B checkpoint}"
: "${DATASET:?Set DATASET to the mixed SFT JSONL file}"

SWIFT_BIN="${SWIFT_BIN:-swift}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/sft}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

export CUDA_VISIBLE_DEVICES NPROC_PER_NODE
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29661}"

mkdir -p "${OUTPUT_DIR}"

"${SWIFT_BIN}" sft \
  --model "${MODEL_PATH}" \
  --dataset "${DATASET}" \
  --output_dir "${OUTPUT_DIR}" \
  --tuner_type full \
  --torch_dtype bfloat16 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-5 \
  --warmup_ratio 0.03 \
  --split_dataset_ratio 0.02 \
  --max_length 8192 \
  --gradient_checkpointing true \
  --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
  --deepspeed zero3 \
  --logging_steps 1 \
  --save_steps 50 \
  --save_total_limit 2 \
  --save_only_model true \
  "$@"
