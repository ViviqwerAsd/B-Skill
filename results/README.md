# B-Skill: Results and Analysis

[Repository](../README.md) · [Paper and appendix](https://arxiv.org/pdf/2612.09352) · [Tables 1 and 2 as CSV](main.csv) · [Evaluation guide](../docs/evaluation.md)

## Interactive tasks

ALFWorld success and WebShop success are percentages. WebShop score is mean task reward on a 0–100 scale, so a partial reward contributes to score but not success. The tables show mean ± sample SD over three runs.

For SkillRL, D2Skill and full B-Skill, success rates come from matched runs on 134 ALFWorld tasks and 500 WebShop instructions per run. WebShop scores and the other five rows use the original evaluations.

### Gemma-4-12B-it

| Method | ALFWorld success | WebShop score | WebShop success |
| :-- | --: | --: | --: |
| Base Model | 32.5 ± 0.9 | 48.5 ± 0.9 | 23.6 ± 1.0 |
| Trajectory Prompt | 35.1 ± 1.3 | 40.4 ± 1.0 | 20.8 ± 1.1 |
| Prompted LLM Skill | 47.8 ± 1.2 | 42.9 ± 1.1 | 21.9 ± 1.0 |
| SkillRL | 59.2 ± 1.1 | 70.2 ± 0.9 | 46.3 ± 0.8 |
| D2Skill | 62.9 ± 0.9 | 73.4 ± 0.7 | 50.1 ± 0.7 |
| B-Skill (SFT Only) | 55.3 ± 1.1 | 66.8 ± 0.9 | 41.9 ± 0.8 |
| B-Skill (outcome only) | 58.0 ± 1.0 | 69.7 ± 0.8 | 45.2 ± 0.7 |
| **B-Skill** | **66.4** ± 0.7 | **77.8** ± 0.6 | **53.6** ± 0.5 |

### Qwen3-4B

| Method | ALFWorld success | WebShop score | WebShop success |
| :-- | --: | --: | --: |
| Base Model | 25.3 ± 1.0 | 35.2 ± 0.2 | 12.7 ± 1.3 |
| Trajectory Prompt | 28.4 ± 1.2 | 34.6 ± 0.5 | 14.5 ± 1.2 |
| Prompted LLM Skill | 39.7 ± 1.0 | 52.6 ± 0.4 | 34.6 ± 1.0 |
| SkillRL | 61.7 ± 0.9 | 68.5 ± 0.8 | 44.5 ± 0.7 |
| D2Skill | 65.9 ± 0.9 | 72.3 ± 0.7 | 50.0 ± 0.6 |
| B-Skill (SFT Only) | 56.8 ± 0.9 | 64.5 ± 0.9 | 39.6 ± 0.7 |
| B-Skill (outcome only) | 60.2 ± 0.8 | 67.9 ± 0.8 | 43.3 ± 0.6 |
| **B-Skill** | **69.4** ± 0.7 | **76.9** ± 0.6 | **54.6** ± 0.4 |

## SearchQA

Accuracy in percent, mean ± sample SD. The paper averages Natural Questions (NQ) and HotpotQA. **Prompted LLM Skill** leads on NQ for both executors, while **B-Skill** leads on HotpotQA and the two-dataset average.

### Gemma-4-12B-it

| Method | NQ | HotpotQA | Average |
| :-- | --: | --: | --: |
| Base Model | 21.2 ± 0.7 | 34.8 ± 0.2 | 28.0 ± 0.5 |
| Trajectory Prompt | 20.6 ± 0.8 | 36.2 ± 0.7 | 28.4 ± 0.5 |
| Prompted LLM Skill | **39.6** ± 0.7 | 44.0 ± 0.8 | 41.8 ± 0.5 |
| SkillRL | 33.8 ± 0.6 | 43.6 ± 0.7 | 38.7 ± 0.4 |
| D2Skill | 35.2 ± 0.7 | 45.1 ± 0.6 | 40.2 ± 0.4 |
| B-Skill (SFT Only) | 32.4 ± 0.6 | 42.2 ± 0.8 | 37.3 ± 0.4 |
| B-Skill (outcome only) | 33.5 ± 0.5 | 43.3 ± 0.7 | 38.4 ± 0.4 |
| **B-Skill** | 37.1 ± 0.5 | **47.7** ± 0.6 | **42.4** ± 0.3 |

### Qwen3-4B

| Method | NQ | HotpotQA | Average |
| :-- | --: | --: | --: |
| Base Model | 20.1 ± 0.1 | 23.8 ± 0.9 | 22.0 ± 0.5 |
| Trajectory Prompt | 20.8 ± 0.3 | 25.2 ± 0.8 | 23.0 ± 0.4 |
| Prompted LLM Skill | **41.5** ± 0.5 | 42.5 ± 0.7 | 42.0 ± 0.4 |
| SkillRL | 39.8 ± 0.4 | 44.4 ± 0.7 | 42.1 ± 0.4 |
| D2Skill | 40.7 ± 0.4 | 45.7 ± 0.6 | 43.2 ± 0.3 |
| B-Skill (SFT Only) | 37.5 ± 0.5 | 41.9 ± 0.8 | 39.7 ± 0.4 |
| B-Skill (outcome only) | 39.3 ± 0.4 | 43.9 ± 0.7 | 41.6 ± 0.4 |
| **B-Skill** | 41.2 ± 0.3 | **48.4** ± 0.5 | **44.8** ± 0.3 |

## Transfer

On **AppWorld Test-Normal** the paper reports one Qwen3-4B run, not a three-run average. A scenario requires success on all three tasks.

| Guidance | Tasks solved | Scenarios solved |
| :-- | --: | --: |
| Base model | 24/168 (14.29%) | 2/56 (3.57%) |
| Same-trajectory prompt | 36/168 (21.43%) | 4/56 (7.14%) |
| SkillRL adaptation | 40/168 (23.81%) | 5/56 (8.93%) |
| B-Skill (SFT only) | 38/168 (22.62%) | 5/56 (8.93%) |
| **B-Skill** | **52/168 (30.95%)** | **9/56 (16.07%)** |

For **Llama-3.1-8B-Instruct**, the same generator was used without retraining. WebShop success was **42.67 ± 1.10%**, compared with 36.13 ± 0.31% for same-trajectory prompting and 27.80 ± 0.80% without skills (500 instructions, three seeds).

## What changes the outcome?

### Whose trajectory?

<p align="center"><img src="../assets/source_model_behavior.png" width="660" alt="Matching the source and executor changes the gain on new tasks for Qwen and Gemma."></p>

The paper swaps the model that supplied the trajectory (left) or ranked the skill candidates (right). The preferred source changes with the executor. In a separate control, giving the prompted teacher the executor's own trajectory closes part of the gap: WebShop success reaches 47.2% on Qwen and 46.4% on Gemma, versus 54.6% and 53.6% for B-Skill.

### Does the reward transfer?

<p align="center"><img src="../assets/reward_transfer.png" width="640" alt="Higher source reward groups have larger gains on five disjoint tasks."></p>

For each source trajectory, the authors rank eight skills by source-task reward, then test each on five different tasks. Each group is a pair of adjacent ranks. The trend is about ranking candidates, not estimating their probability of success.

### What does each revision keep?

<p align="center"><img src="../assets/repeated_updates.png" width="700" alt="Successive updates with both a previous skill and a fresh trajectory outperform removing either input."></p>

After the first update, the controls either drop the existing skill or replay the same trajectory. The full method keeps the skill and adds a new trajectory at each step.

### Repair versus preservation

<p align="center"><img src="../assets/paired_evidence.png" width="700" alt="Outcome-only training fixes more failures than SFT but preserves fewer successes. Paired reward improves both."></p>

Outcome-only RL rewards any success equally. Paired evidence separates a repair from an already successful run. Relative to SFT, the paper reports **+18.6 percentage points** in failures repaired and **+6.5 points** in successes preserved.

| Removed term | Diagnostic | Full | Without term | Task score: full → without |
| :-- | :-- | --: | --: | --: |
| SFT prior | Valid format | 96.2% | 82.8% | 77.4 → 68.4 |
| Failure penalty | Persistent failure | 39.3% | 50.8% | 77.4 → 71.8 |
| Token reward | Tokens per success | 6.3k | 7.5k | 77.4 → 77.2 |

### Prior strength

<p align="center"><img src="../assets/nu_sensitivity.png" width="600" alt="On WebShop development instructions, both curves peak at prior strength 0.2."></p>

This sweep uses the WebShop **development** split. The paper uses ν = 0.2 for the main experiments.
