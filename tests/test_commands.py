"""Exercise the CLI and Parquet boundary without a running model service."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data.generate_skills import main as generate_targets

ROOT = Path(__file__).parents[1]
SKILL = (ROOT / "examples/skill.xml").read_text().strip()


def run(module, *args):
    return subprocess.check_output([sys.executable, "-m", module, *args], text=True, cwd=ROOT)


class CommandTests(unittest.TestCase):
    def test_webshop_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "raw/qwen/bskill/seed0"
            folder.mkdir(parents=True)
            rows = [
                {"task_index": i, "seed": 0, "method": "bskill", "final_reward": r}
                for i, r in enumerate([1, 0.5])
            ]
            (folder / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            result = json.loads(run("evaluation.summarize_webshop", tmp))["summary"][0]
            self.assertEqual(result["score_mean"], 75)
            self.assertEqual(result["succ_mean"], 50)

    @unittest.skipUnless(
        all(importlib.util.find_spec(lib) for lib in ("pyarrow", "pandas")),
        "Install requirements.txt to test the Parquet export",
    )
    def test_teacher_to_parquet(self):
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            rollouts = root / "source.jsonl"
            config = json.loads((ROOT / "configs/webshop.json").read_text())
            config["sources"][0]["path"] = str(rollouts)
            manifest.write_text(json.dumps(config))
            rows = [
                {"task_index": i, "model": "Qwen3.6-27B", "instruction": "Find a shelf", "final_reward": 0.5}
                for i in range(1500, 1512)
            ]
            rollouts.write_text("".join(json.dumps(r) + "\n" for r in rows))
            create, update = root / "create.jsonl", root / "update.jsonl"
            args = ["generate", "--manifest", str(manifest), "--model", "teacher", "--output"]
            with patch("data.generate_skills.generate", return_value=SKILL):
                with patch.object(sys, "argv", [*args, str(create)]):
                    generate_targets()
                with patch.object(sys, "argv", [*args, str(update), "--skills", str(create)]):
                    generate_targets()
            run("data.build_training_data", "--inputs", create, update, "--out-dir", root)
            run("data.build_rl_data", "--input", root / "rl.jsonl", "--output-dir", root)
            train = pq.read_table(root / "train.parquet").to_pylist()
            val = pq.read_table(root / "val.parquet").to_pylist()
            self.assertEqual(len(train) + len(val), 12)
            self.assertEqual({row["ability"] for row in train}, {"create", "update"})
            self.assertEqual(train[0]["extra_info"]["target_model"], "Qwen3.6-27B")
            self.assertEqual(train[0]["prompt"][-1]["role"], "user")
