# Evaluating a fixed agent

[Overview](../README.md) · [Training](training.md) · [Results](../results/README.md)

Keep the executor fixed. Collect a source trajectory, generate a skill once, and give it to the **same executor on a different task**. Select new tasks of the same type before looking at their outcomes.

## Generate a skill

Serve the trained generator behind an OpenAI-compatible chat endpoint. For example, with a Hugging Face export of the trained actor:

```bash
vllm serve /path/to/generator --served-model-name bskill --port 8000
```

In another shell, run the following commands from the repository root. The first endpoint below serves the **executor** (Qwen3-4B); the CLI's default endpoint on port 8000 serves the **generator**.

```bash
python -m trajectory.collect_webshop --api-base http://127.0.0.1:8020/v1 \
  --model Qwen3-4B --start 1500 --limit 1 --temperature 0.4 --disable-thinking \
  --output outputs/source.jsonl

python -m bskill outputs/source.jsonl --row 0 --output outputs/skill.xml
python -m trajectory.collect_webshop --api-base http://127.0.0.1:8020/v1 \
  --model Qwen3-4B --start 1501 --limit 1 --temperature 0.4 --disable-thinking \
  --skill-file outputs/skill.xml --output outputs/next.jsonl
python -m bskill outputs/next.jsonl --row 0 --previous-skill outputs/skill.xml \
  --output outputs/revised.xml
```

The last command illustrates a second update. For iterative experiments, collect each new trajectory under the current guidance. Use `--preview` to inspect a prompt or `--api` for an alternative chat completions endpoint. Set `BSKILL_API_KEY` only if the generator endpoint requires authentication.

## WebShop

Set up the [official environment](https://github.com/princeton-nlp/WebShop) and add its checkout to `PYTHONPATH`. Run the same instructions and seeds for each method. Below is a **one-skill smoke test** on ten test instructions.

```bash
python -m evaluation.evaluate_webshop --api-base http://127.0.0.1:8020/v1 \
  --model Qwen3-4B --method bskill --skill-file outputs/skill.xml \
  --start 0 --limit 10 --seed 0 \
  --output outputs/raw/qwen/bskill/seed0/tasks.jsonl

python -m evaluation.summarize_webshop outputs
```

For a full comparison use 500 test instructions, seeds 0, 1 and 2, and a separate output path for every seed and method. Files are append-only. The summary groups `raw/<model>/<method>/seed<seed>/*.jsonl` and reports mean task score, exact success rate and between-seed sample SD.

## ALFWorld and SearchQA

Install the [SkillRL environment managers](../THIRD_PARTY.md) with the corresponding benchmark resources. Set `SKILLRL_DIR` to the checkout and put it on your Python path.

```bash
export PYTHONPATH="$SKILLRL_DIR:${PYTHONPATH:-}"

python -m evaluation.evaluate_alfworld --skillrl-repo "$SKILLRL_DIR" \
  --api-base http://127.0.0.1:8020/v1 --model Qwen3-4B --method bskill \
  --skill-file alfworld-skills.json --episodes 134 --seed 0 --output outputs/alfworld.jsonl

python -m evaluation.evaluate_searchqa --data-file nq-test.parquet \
  --search-url http://127.0.0.1:8030/retrieve --api-base http://127.0.0.1:8020/v1 \
  --model Qwen3-4B --method bskill --skill-file nq-skills.json \
  --seed 0 --output outputs/nq.jsonl
```

Use SkillRL-format search Parquet with `env_kwargs` containing `question`, `ground_truth` and `data_source`. Start the retrieval service separately. Evaluate NQ and HotpotQA independently and average their answer accuracies. Use `--method no_skill` without a skill file to collect the target IDs for a fixed evaluation set. Check ALFWorld game file coverage across batches.

## AppWorld

Use an isolated [AppWorld](https://github.com/StonyBrookNLP/appworld) installation. The benchmark executes generated Python actions. Keep the source split at `train` and use `test_normal` only for evaluation.

```bash
python -m trajectory.collect_appworld --api-base http://127.0.0.1:8020/v1 \
  --model Qwen3-4B --splits test_normal --method bskill --skill-file appworld-skills.json \
  --temperature 0.4 --disable-thinking --output outputs/appworld.jsonl
```

Task success uses the verifier, not the agent's completion signal. A scenario succeeds when all three tasks pass.

## Guidance formats

- `--method no_skill`: no skill file.
- `--method bskill`: one [XML document](../examples/skill.xml) for a task family, or a JSON object mapping held-out IDs to complete XML strings.
- `--method trajectory` or `--method prompted`: a plain text trajectory or prompted skill, or the same JSON mapping with text values.
- `--method skillrl`: supply `--skillrl-skills-json` to WebShop, ALFWorld or SearchQA. WebShop also accepts `--method d2skill --d2skill-skills-json` for an exported skill bank.

| Task family | JSON key (string) | Metric |
| :-- | :-- | :-- |
| WebShop | Task index | Mean score × 100; percentage scoring 1 |
| ALFWorld | Game file path | Percentage won |
| SearchQA | Zero-based Parquet row index | Answer accuracy |
| AppWorld | Task ID | Task and scenario completion |
