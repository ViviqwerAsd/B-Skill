#!/usr/bin/env bash
set -euo pipefail

: "${VERL_DIR:?Set VERL_DIR to a verl checkout}"
: "${MODEL_PATH:?Set MODEL_PATH to the B-Skill SFT checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the RL training parquet}"
: "${VAL_FILE:?Set VAL_FILE to the RL validation parquet}"
BSKILL_OUTCOME_EVAL_URL="${BSKILL_OUTCOME_EVAL_URL:-http://127.0.0.1:18200/evaluate_skill}"
BSKILL_SFT_SCORE_URL="${BSKILL_SFT_SCORE_URL:-http://127.0.0.1:18300/score}"
BSKILL_REWARD_MODE="${BSKILL_REWARD_MODE:-full}"

PYTHON="${PYTHON:-python3}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/rl}"
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONPATH="${PACKAGE_ROOT}:${VERL_DIR}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export BSKILL_PRIOR_STRENGTH="${BSKILL_PRIOR_STRENGTH:-0.2}"
export BSKILL_INVALID_PENALTY="${BSKILL_INVALID_PENALTY:-1.0}"
export BSKILL_REWARD_TIMEOUT="${BSKILL_REWARD_TIMEOUT:-600}"
export BSKILL_REWARD_RETRIES="${BSKILL_REWARD_RETRIES:-1}"

mkdir -p "${OUTPUT_DIR}"

"${PYTHON}" -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="[${TRAIN_FILE}]" \
  data.val_files="[${VAL_FILE}]" \
  data.train_batch_size=16 \
  data.max_prompt_length=14336 \
  data.max_response_length=4096 \
  data.filter_overlong_prompts=True \
  data.return_raw_chat=True \
  data.truncation=error \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.response_length=4096 \
  reward.custom_reward_function.path="${PACKAGE_ROOT}/bskill/reward.py" \
  reward.custom_reward_function.name=compute_score \
  +reward.custom_reward_function.reward_kwargs.nu="${BSKILL_PRIOR_STRENGTH}" \
  +reward.custom_reward_function.reward_kwargs.mode="${BSKILL_REWARD_MODE}" \
  +reward.custom_reward_function.reward_kwargs.eval_url="${BSKILL_OUTCOME_EVAL_URL}" \
  +reward.custom_reward_function.reward_kwargs.sft_url="${BSKILL_SFT_SCORE_URL}" \
  +reward.custom_reward_function.reward_kwargs.invalid_penalty="${BSKILL_INVALID_PENALTY}" \
  +reward.custom_reward_function.reward_kwargs.timeout="${BSKILL_REWARD_TIMEOUT}" \
  +reward.custom_reward_function.reward_kwargs.retries="${BSKILL_REWARD_RETRIES}" \
  reward.reward_manager.name=naive \
  trainer.logger='["console"]' \
  trainer.n_gpus_per_node=8 \
  trainer.nnodes=1 \
  trainer.default_local_dir="${OUTPUT_DIR}" \
  trainer.rollout_data_dir="${OUTPUT_DIR}/rollouts" \
  trainer.validation_data_dir="${OUTPUT_DIR}/validation" \
  trainer.resume_mode=disable \
  trainer.save_freq=25 \
  trainer.test_freq=-1 \
  trainer.val_before_train=False \
  trainer.total_epochs=1 \
  trainer.total_training_steps=200 \
  "$@"
