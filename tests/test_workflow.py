"""CPU integration checks using fixed fixtures, no model downloads or benchmark data."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bskill.__main__ import read_trajectory
from bskill.skills import messages_for
from bskill.trajectories import compact_appworld, load_source
from data.build_rl_data import normalize, split_contexts
from data.build_training_data import build
from data.generate_skills import key, read_jsonl, revision_pairs
from evaluation.guidance import load_guidance
from training.sft_score_server import calibration_pairs
from training.webshop_feedback_server import BatchedEvaluator, parse_args

EXAMPLES = Path(__file__).parents[1] / "examples"
SKILL = (EXAMPLES / "skill.xml").read_text().strip()


def webshop_row(i):
    return {
        "task_index": i,
        "dataset": "webshop",
        "split": "train",
        "model": "Qwen3.6-27B",
        "instruction": "Find a shelf",
        "steps": [{"step": 0, "action": "search[shelf]"}],
        "final_reward": 0.5,
        "success": True,
    }


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.file = self.path / "trajectories.jsonl"
        self.source = {"dataset": "webshop", "kind": "jsonl", "path": self.file, "name": "one"}

    def test_rollout_to_training_and_inference(self):
        self.file.write_text("".join(json.dumps(webshop_row(i)) + "\n" for i in range(1500, 1508)))
        items = list(load_source(self.source))
        self.assertEqual(items[0]["outcome"], "failure")
        self.assertNotIn("Qwen", items[0]["compacted"])
        self.assertEqual(read_trajectory(self.file, 0), items[0]["compacted"])
        creation = [{**item, "skill": SKILL} for item in items]
        revisions = list(revision_pairs(items, {key(r): r for r in creation}))
        self.assertEqual(len(revisions), 8)
        self.assertTrue(all(r["task_id"] != r["previous_task_id"] for r in revisions))
        build(creation + [{**r, "skill": SKILL} for r in revisions], self.path, 0.5, 0)
        sft_pairs = list(calibration_pairs(self.path / "sft.jsonl", 100))
        self.assertEqual(len(sft_pairs), 8)
        self.assertTrue(all(label == SKILL for _, label in sft_pairs))
        rows = [normalize(row, i) for i, row in enumerate(read_jsonl(self.path / "rl.jsonl"))]
        train, val = split_contexts(rows, 1, 42)
        self.assertEqual((len(train), len(val)), (6, 2))
        self.assertTrue(
            {r["extra_info"]["task_id"] for r in train}.isdisjoint(r["extra_info"]["task_id"] for r in val)
        )
        for row in rows:
            info = row["extra_info"]
            trace = items[info["record_index"]]["compacted"]
            self.assertEqual(row["prompt"], messages_for(trace, info["previous_skill"]))
            self.assertTrue(info["sft_prompt"].endswith("<|im_start|>assistant\n"))
            self.assertNotIn("skill", info)
            self.assertNotIn("sft_prior_p", info)
        self.assertEqual(load_guidance("bskill", EXAMPLES / "skill.xml")(100), SKILL)

    def test_split_guard(self):
        for row in (webshop_row(0), {**webshop_row(1501), "split": "test"}):
            self.file.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                list(load_source(self.source))

    def test_appworld_requires_verifier_success(self):
        row = {"task_completed": True, "evaluation": {"success": False}}
        self.assertEqual(compact_appworld("test", 0, row)["outcome"], "failure")

    def test_matched_feedback_resets_task_and_seed(self):
        class Env:
            def __init__(self, **kwargs):
                self.server = SimpleNamespace(goals=range(1600), user_sessions={})
                self.instruction_text = "Find a shelf"

            def reset(self, session):
                if self.server.user_sessions:
                    raise RuntimeError("Reused session state")
                self.server.user_sessions[str(session)] = True
                return "search", None

            def get_available_actions(self):
                return {"has_search_bar": True}

            def step(self, action):
                return "end", 1.0 if action == "search[good]" else 0.5, True, {}

        with patch.dict(sys.modules, {"web_agent_site.envs": SimpleNamespace(WebAgentTextEnv=Env)}):
            with patch.object(sys, "argv", ["webshop_feedback_server"]):
                feedback = BatchedEvaluator(parse_args())
        responses = [
            ("search[bad]", {"usage": {"completion_tokens": 10}}),
            ("search[good]", {"usage": {"completion_tokens": 8}}),
        ]
        info = {"dataset": "webshop", "target_model": "Qwen3.6-27B", "task_id": 1500, "seed": 2}
        with patch("training.webshop_feedback_server.post_chat", side_effect=responses) as chat:
            pair = feedback.evaluate_batch([{"skill": SKILL, "extra_info": info}])[0]
        self.assertEqual((pair["old_success"], pair["success"]), (False, True))
        self.assertEqual((pair["old_tokens"], pair["tokens"]), (10, 8))
        old, new = [call.kwargs for call in chat.call_args_list]
        for name in ("seed", "model", "temperature", "top_p"):
            self.assertEqual(old[name], new[name])
        self.assertNotIn(SKILL, old["messages"][1]["content"])
        self.assertIn(SKILL, new["messages"][1]["content"])
