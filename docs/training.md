# Training B-Skill

[Overview](../README.md) · [Configuration](../configs/paper.yaml) · [Evaluation](evaluation.md)

The generator starts from Qwen2.5-7B. Qwen3.6-27B and Gemma-4-31B-it stay frozen. A teacher writes skills for the **other** model's trajectories; during RL, the **original** model supplies execution feedback.

Run commands from the repository root. Use separate environments for the benchmark, [ms-swift](https://github.com/modelscope/ms-swift), [verl](https://github.com/verl-project/verl/tree/1d20c98f9bec6fa9aad4470c4b54c19a2a70f04e) and the score service. The [dependency list](../THIRD_PARTY.md) links the environment setup instructions.

## Prepare the data

Install the CPU-side utilities with `python -m pip install -r requirements.txt`. The example below uses the official WebShop human-goal catalog, a Qwen executor on port 8010 and a Gemma teacher on port 8011. Match `--model` to the name advertised by each endpoint.

**1. Collect source trajectories.** From an environment with WebShop and its index installed, put the WebShop checkout on `PYTHONPATH`. The [official split](https://github.com/princeton-nlp/WebShop/blob/master/baseline_models/env.py) reserves indices 0–499 for test and 500–1499 for development. Collection starts at training index 1500.

```bash
python -m trajectory.collect_webshop \
  --api-base http://127.0.0.1:8010/v1 --model Qwen3.6-27B \
  --start 1500 --limit 128 --seed 0 --disable-thinking \
  --output outputs/webshop-qwen.jsonl
```

**2. Create and revise skills.** Each entry in the [manifest](../configs/webshop.json) groups trajectories from one executor and one task type. Give each source a unique name. The revision step pairs a previous skill with a different task from the same source. The generator sees the compacted trajectory, not the executor name.

```bash
python -m data.generate_skills --manifest configs/webshop.json \
  --api http://127.0.0.1:8011/v1/chat/completions --model gemma-4-31B-it \
  --output outputs/create.jsonl

python -m data.generate_skills --manifest configs/webshop.json \
  --api http://127.0.0.1:8011/v1/chat/completions --model gemma-4-31B-it \
  --skills outputs/create.jsonl --output outputs/update.jsonl
```

Generation resumes from completed rows. Use a new output file when changing the source data or teacher. For the reverse direction, collect Gemma trajectories, change the manifest, and use Qwen as teacher.

**3. Prepare supervised pairs and RL contexts.** Pass all creation and revision files to `--inputs`. The split groups rows by dataset and source task ID. SFT records contain the teacher response. RL records contain only the prompt and replay metadata.

```bash
python -m data.build_training_data --inputs outputs/create.jsonl outputs/update.jsonl \
  --out-dir prepared --sft-ratio 0.5 --seed 42
python -m data.build_rl_data --input prepared/rl.jsonl --output-dir prepared/rl
```

The fraction above is for the small WebShop example. Appendix A uses 9,570 SFT pairs (5,053 creation, 4,517 revision) and 10,472 RL contexts. Use training splits only. The [compactor](../bskill/trajectories.py) also accepts AppWorld, telecom simulations and search trajectories. For other environments, connect the corresponding verifier using the paired feedback interface below.

## Train the generator

**SFT.** Install ms-swift with DeepSpeed. The launcher uses full-parameter tuning, bf16, ZeRO-3, one epoch and a learning rate of `1e-5`.

```bash
MODEL_PATH=Qwen/Qwen2.5-7B DATASET=prepared/sft.jsonl bash training/run_sft.sh
```

**Frozen scorer.** Set `SFT_CKPT` to the actual saved checkpoint directory, not its parent. In a separate environment, install PyTorch, Transformers, Accelerate, FastAPI and Uvicorn. Estimate the mean and standard deviation of target log probabilities once. Use the same tokenizer and chat template for SFT and RL.

```bash
export SFT_CKPT=/path/to/checkpoint
python -m training.sft_score_server --model "$SFT_CKPT" \
  --calibrate prepared/sft.jsonl --limit 256 --stats prepared/stats.json
python -m training.sft_score_server --model "$SFT_CKPT" --stats prepared/stats.json
```

The scorer serves `POST /score` on port 18300. It scores only candidate tokens, then converts the mean log probability to the prior preference using the calibration statistics.

## Paired feedback

In the WebShop environment, start the feedback service. It sends the same task to the same model with the same decoding seed, once with the previous skill (or no skill) and once with the candidate.

```bash
python -m training.webshop_feedback_server --disable-thinking \
  --qwen-api-base http://127.0.0.1:8010/v1 --gemma-api-base http://127.0.0.1:8011/v1 \
  --temperature 0.6 --top-p 0.95 --port 18200
```

A custom environment can implement `POST /evaluate_skill`. The request contains `skill` and `extra_info` (dataset, task ID, target model, seed and optional previous skill). Return binary outcomes and action-generation completion tokens:

```json
{"old_success": false, "old_tokens": 100, "success": true, "tokens": 80}
```

Only an exact final score of 1 counts as WebShop success. Completion-token savings affect the reward only when both executions succeed. Invalid XML earns −1 without an environment call.

## GRPO

Run in the verl environment with both services reachable from the workers. Allocate separate devices for the frozen scorer and feedback models. The generator launcher targets eight GPUs and uses the standard verl reward manager.

```bash
VERL_DIR=/path/to/verl MODEL_PATH=/path/to/checkpoint \
TRAIN_FILE="$PWD/prepared/rl/train.parquet" VAL_FILE="$PWD/prepared/rl/val.parquet" \
BSKILL_SFT_SCORE_URL=http://127.0.0.1:18300/score \
BSKILL_OUTCOME_EVAL_URL=http://127.0.0.1:18200/evaluate_skill \
  bash training/run_rl.sh
```

Append `--cfg job` to inspect the configuration without starting training. The main setting uses 16 contexts and 8 candidates per step, a 4,096-token response limit and 200 steps. Adjust the step budget for small inputs, e.g. append `trainer.total_training_steps=1`. Export the resulting actor checkpoint in Hugging Face format before serving it for [inference](evaluation.md).

| Experiment | Setting |
| :-- | :-- |
| Full B-Skill | `BSKILL_REWARD_MODE=full` and `BSKILL_PRIOR_STRENGTH=0.2` |
| Outcome-only RL | `BSKILL_REWARD_MODE=outcome` |
| No SFT prior | `BSKILL_PRIOR_STRENGTH=0` |
| No persistent-failure penalty | `BSKILL_REWARD_MODE=no_failure_penalty` |
| No token reward | `BSKILL_REWARD_MODE=no_token_reward` |
| SFT only | Evaluate the frozen SFT checkpoint directly |
