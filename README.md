<h1 align="center">B-Skill: Training an LLM to Generate<br>Agent Skills Through Bayesian Updating</h1>

<p align="center">
  Xinyi Wang<sup>1</sup>, Jinyi Han<sup>2</sup>, Zishang Jiang<sup>1</sup>, Tingyun Li<sup>1</sup>, Jiaqing Liang<sup>1</sup><br>
  <sup>1</sup>Fudan University &nbsp; · &nbsp; <sup>2</sup>East China Normal University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.09352"><img src="https://img.shields.io/badge/AAAI-2027-1155A3" alt="AAAI 2027"></a>
  <a href="https://arxiv.org/abs/2612.09352"><img src="https://img.shields.io/badge/arXiv-2612.09352-B31B1B" alt="arXiv 2612.09352"></a>
  <a href="https://arxiv.org/pdf/2612.09352"><img src="https://img.shields.io/badge/PDF-Paper_%2B_Appendix-374151" alt="Paper with appendix"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-287859" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="docs/training.md">Training</a> &nbsp; · &nbsp;
  <a href="docs/evaluation.md">Evaluation</a> &nbsp; · &nbsp;
  <a href="results/README.md">Results & analysis</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

**The same skill can help one agent and hurt another.** B-Skill trains a 7B language model to write or revise skills from the agent's own trajectory. Only the skill generator is trained. The agent that uses the skill stays frozen.

<p align="center">
  <img src="assets/method_overview.png" width="100%" alt="B-Skill training: supervised skill proposals, paired executions of old and candidate skills, and a Bayesian reward for GRPO.">
</p>

**How it works.** Supervised fine-tuning teaches the generator to turn experience into reusable procedures. During RL, a fixed feedback model tries the current and proposed skills on the same task. B-Skill combines this comparison with the frozen SFT model's preference to reward repairs, penalize regressions and credit shorter solutions when both succeed.

**At inference**, the generator reads the task, trajectory and optional previous skill, then writes one skill in a single call. The same agent uses it on a different task of the same type. No candidate search is needed.

## Main results

On WebShop, a fixed prompted skill raises Qwen's score by **17.4 points** but lowers Gemma's by **5.6**. Conditioning on each agent's behavior improves both scores.

<p align="center">
  <img src="assets/intro_main_results.png" width="640" alt="WebShop score: Gemma goes from 48.5 to 77.8 and Qwen from 35.2 to 76.9 with B-Skill.">
</p>

| Benchmark | Fixed executor | Base | SkillRL | D2Skill | **B-Skill** |
| :-- | :-- | --: | --: | --: | --: |
| ALFWorld | Gemma-4-12B-it | 32.5 | 59.2 | 62.9 | **66.4** |
| ALFWorld | Qwen3-4B | 25.3 | 61.7 | 65.9 | **69.4** |
| WebShop | Gemma-4-12B-it | 23.6 | 46.3 | 50.1 | **53.6** |
| WebShop | Qwen3-4B | 12.7 | 44.5 | 50.0 | **54.6** |
| SearchQA | Gemma-4-12B-it | 28.0 | 38.7 | 40.2 | **42.4** |
| SearchQA | Qwen3-4B | 22.0 | 42.1 | 43.2 | **44.8** |

*Tables 1–2: three-run means (%). ALFWorld and WebShop use success rate; SearchQA averages NQ and HotpotQA accuracy. The figure above shows WebShop score, which also credits partial progress.*

[Full tables and standard deviations](results/README.md) · [CSV](results/main.csv) · [Transfer to AppWorld and Llama](results/README.md#transfer)

### What makes an update useful?

<p align="center">
  <img src="assets/repeated_updates.png" width="49%" alt="Successive skill updates need both a new trajectory and the previous skill.">
  <img src="assets/paired_evidence.png" width="49%" alt="Paired evidence improves both failure repair and success preservation.">
</p>

Keeping the previous skill lets the generator retain earlier corrections. A fresh trajectory tells it what to change next. Compared with SFT alone, the full reward improves failure repair by **18.6 percentage points** and success preservation by **6.5 points**. [See the analysis](results/README.md#what-changes-the-outcome).

## Quick start

The reward example and prompt preview use only Python 3.10+.

```bash
git clone https://github.com/ViviqwerAsd/B-Skill.git
cd B-Skill
python -m examples.reward
python -m bskill examples/trajectory.txt --preview
```

The [example](examples/reward.py) holds the SFT prior fixed and compares four outcomes. Saving 20% of the tokens matters only if both executions succeed.

```text
Outcome               Old  New   Evidence     Reward
Repair                  0    1       1.00    +0.6466
Preserve success        1    1       0.55    +0.0625
Persistent failure      0    0       0.25    -0.3151
Regression              1    0       0.00    -0.6466
```

### Create or revise a skill

Serve your trained generator as `bskill` at `http://127.0.0.1:8000/v1`, or set `--api` to the full chat completions URL and `--model` to its served name.

```bash
python -m bskill examples/trajectory.txt --output outputs/skill.xml
python -m bskill examples/next-trajectory.txt --previous-skill outputs/skill.xml --output outputs/revised.xml
```

Use a fresh trajectory for each revision. The CLI also accepts a rollout JSONL file with `--row 0`. Inspect the [creation prompt](prompts/skill_creation.txt), [revision prompt](prompts/skill_revision.txt) and [example XML](examples/skill.xml).

| Workflow | Code |
| :-- | :-- |
| [Collect trajectories and build training data](docs/training.md#prepare-the-data) | [Collectors](trajectory/) · [Data pipeline](data/) |
| [Train the generator](docs/training.md#train-the-generator) | [SFT](training/run_sft.sh) · [GRPO](training/run_rl.sh) · [Configuration](configs/paper.yaml) |
| [Score a candidate](docs/training.md#paired-feedback) | [Equations](bskill/core.py) · [Reward hook](bskill/reward.py) · [Feedback service](training/webshop_feedback_server.py) |
| [Evaluate a fixed agent](docs/evaluation.md) | [WebShop](evaluation/evaluate_webshop.py) · [ALFWorld](evaluation/evaluate_alfworld.py) · [SearchQA](evaluation/evaluate_searchqa.py) · [AppWorld](trajectory/collect_appworld.py) |

## Citation

```bibtex
@misc{wang2026bskill,
  title         = {{B-Skill}: Training an {LLM} to Generate Agent Skills Through Bayesian Updating},
  author        = {Xinyi Wang and Jinyi Han and Zishang Jiang and
                   Tingyun Li and Jiaqing Liang},
  year          = {2026},
  eprint        = {2612.09352},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  note          = {Accepted at AAAI 2027},
  url           = {https://arxiv.org/abs/2612.09352}
}
```

B-Skill code is released under the [MIT License](LICENSE). See [third-party components](THIRD_PARTY.md) for dependencies and attribution.
