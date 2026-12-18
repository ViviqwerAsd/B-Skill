# Dependencies and attribution

The [MIT license](LICENSE) covers the original code in this repository. Paper figures in [assets](assets/) are from [Wang et al., B-Skill](https://arxiv.org/abs/2612.09352). External code, model weights and datasets retain their own terms.

## Training

| Component | Role |
| :-- | :-- |
| [ms-swift](https://github.com/modelscope/ms-swift) | Full-parameter SFT with DeepSpeed ZeRO-3 |
| [verl](https://github.com/verl-project/verl/tree/1d20c98f9bec6fa9aad4470c4b54c19a2a70f04e) | GRPO, custom rewards and vLLM rollouts |
| [Transformers](https://github.com/huggingface/transformers) | Frozen SFT likelihoods |
| [vLLM](https://github.com/vllm-project/vllm) | OpenAI-compatible model serving |

## Environments and evaluation

- [WebShop](https://github.com/princeton-nlp/WebShop): text environment, catalog and human shopping instructions.
- [AppWorld](https://github.com/StonyBrookNLP/appworld): interactive API tasks and official goal verifier.
- [tau2-bench](https://github.com/sierra-research/tau2-bench): telecom simulations.
- [ALFWorld](https://github.com/alfworld/alfworld): text-based household tasks.
- [Natural Questions](https://ai.google.com/research/NaturalQuestions) and [HotpotQA](https://hotpotqa.github.io/): search-augmented question answering.
- [SkillRL](https://github.com/aiming-lab/SkillRL/tree/8e66726ed866a4e0a7f053586a41022798192e6c): ALFWorld and SearchQA environment managers, action projection and retrieval baseline.
- D2Skill (Tu et al., cited in the paper): supply the baseline's trained skill bank separately.
