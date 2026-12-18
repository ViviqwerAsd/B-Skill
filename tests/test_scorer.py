"""Optional CPU smoke test with a small, randomly initialized Qwen2 model."""

import importlib.util
import math
import tempfile
import unittest

from training.sft_score_server import load_scorer


@unittest.skipUnless(
    all(importlib.util.find_spec(lib) for lib in ("transformers", "accelerate", "torch")),
    "Install the frozen scorer dependencies for this test",
)
class ScorerTest(unittest.TestCase):
    def test_only_response_tokens_count(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        vocab = {"[UNK]": 0, "task": 1, "skill": 2, "check": 3}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
        config = Qwen2Config(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            bos_token_id=0,
            eos_token_id=0,
        )
        model = Qwen2ForCausalLM(config).to(dtype=torch.bfloat16).eval()
        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            tokenizer.save_pretrained(folder)
            score = load_scorer(folder)
            value = score("task check ", "skill check")
        with torch.inference_mode():
            ids = torch.tensor([[1, 3, 2, 3]])
            labels = torch.tensor([[-100, -100, 2, 3]])
            expected = -model(input_ids=ids, labels=labels).loss.item()
        self.assertTrue(math.isfinite(value))
        self.assertAlmostEqual(value, expected, delta=0.02)
