import math
import unittest
from pathlib import Path
from unittest.mock import patch

from bskill import bayesian_reward, paired_evidence, sft_compatibility
from bskill.reward import compute_score, compute_score_batched
from bskill.skills import messages_for, parse_skill

SKILL = (Path(__file__).parents[1] / "examples/skill.xml").read_text().strip()


class RewardTests(unittest.TestCase):
    def test_evidence_cases_and_clipping(self):
        for old, new, expected in [(0, 1, 1), (1, 0, 0), (0, 0, 0.25), (1, 1, 0.55)]:
            self.assertAlmostEqual(paired_evidence(old, new, 100, 80), expected)
        self.assertEqual(paired_evidence(1, 1, 10, 40), 0.25)
        self.assertEqual(paired_evidence(1, 1, 10, 0), 0.75)
        with self.assertRaises(ValueError):
            paired_evidence(0, 0.25, 10, 8)

    def test_prior_and_reward_bounds(self):
        self.assertEqual(sft_compatibility(-4, -4, 0.1), 0.5)
        self.assertEqual(sft_compatibility(-100, 0, 0), 0)
        self.assertAlmostEqual(bayesian_reward(0.5, 1), math.log(2.1 / 1.1))
        self.assertEqual(bayesian_reward(0.5, 0.5), 0)
        for eta in (0, 0.5, 1):
            for nu in (0, 0.2, 0.999):
                self.assertGreater(bayesian_reward(eta, 1, nu), 0)
                self.assertLess(bayesian_reward(eta, 0, nu), 0)
        with self.assertRaises(ValueError):
            bayesian_reward(0.5, 0.5, 1.0)

    def test_schema_and_prompt_boundary(self):
        self.assertEqual(parse_skill(SKILL)["name"], "track-rejected-options")
        trace = "Example with {braces} and [Existing B-Skill]"
        self.assertIn(trace, messages_for(trace)[1]["content"])
        revision = messages_for(trace, SKILL)[1]["content"]
        self.assertIn(SKILL, revision)
        self.assertIn(trace, revision)
        for bad in ("", SKILL * 2, SKILL.replace("trigger", "name"), SKILL.replace("<name>", "<name>!")):
            self.assertEqual(compute_score("test", bad)["score"], -1)

    def test_ablations_and_missing_data(self):
        info = {"old_success": 0, "skill_eval": {"success": 0}, "sft_prior_p": 0.5}
        self.assertEqual(compute_score("test", SKILL, extra_info=info, mode="no_failure_penalty")["score"], 0)
        self.assertEqual(compute_score("test", SKILL, extra_info=info, mode="outcome")["score"], 0)
        del info["sft_prior_p"]
        self.assertAlmostEqual(
            compute_score("test", SKILL, extra_info=info, nu=0)["score"], math.log(1.25 / 1.75)
        )
        with self.assertRaises(ValueError):
            compute_score("test", SKILL, extra_info={"skill_eval": {"success": 0}}, nu=0)
        with self.assertRaises(RuntimeError):
            compute_score("test", SKILL, extra_info={"skill_eval": {"error": "timeout"}})

    @patch("bskill.reward._post_json")
    def test_mixed_batch_preserves_order(self, post):
        post.return_value = {"results": [{"old_success": 0, "success": 1}]}
        local = {"sft_prior_p": 0.5, "old_success": 1, "skill_eval": {"success": 0}}
        results = compute_score_batched(
            ["test"] * 3,
            [SKILL, "bad", SKILL],
            [None] * 3,
            [{"sft_prior_p": 0.5}, {}, local],
            batch_url="test",
        )
        self.assertEqual(len(post.call_args.args[1]["items"]), 1)
        self.assertEqual([r["format_valid"] for r in results], [1, 0, 1])
        self.assertAlmostEqual(results[0]["score"], -results[2]["score"])
