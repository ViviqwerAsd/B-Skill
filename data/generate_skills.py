"""Build creation or revision targets from a manifest, resuming completed rows."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bskill.skills import generate, messages_for, parse_skill
from bskill.trajectories import load_source


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def key(row):
    return row["source"], row["record_index"], row.get("previous_record_index")


def revision_pairs(items: list[dict], previous: dict):
    """Pair within a manifest source (one executor, split and task family)."""
    if len(items) < 2:
        raise ValueError("Revisions require two or more source tasks")
    for i, item in enumerate(items):
        old = previous.get(key(item))
        if not old:
            continue
        if old["task_id"] != item["task_id"] or old["compacted"] != item["compacted"]:
            raise ValueError("Creation rows and manifest must describe the same trajectories")
        for offset in range(1, len(items)):
            other = items[(i + offset) % len(items)]
            if other["task_id"] != item["task_id"]:
                break
        else:
            raise ValueError("Revisions require distinct task IDs in each source")
        yield {
            **other,
            "previous_skill": old["skill"],
            "previous_record_index": item["record_index"],
            "previous_task_id": item["task_id"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--skills", type=Path, help="Creation JSONL for revision targets")
    parser.add_argument("--api", default="http://127.0.0.1:8010/v1/chat/completions")
    parser.add_argument("--model", required=True, help="Teacher, not the trajectory executor")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()
    sources = json.loads(args.manifest.read_text(encoding="utf-8"))["sources"]
    if not sources or len({s["name"] for s in sources}) != len(sources):
        parser.error("The manifest needs nonempty, distinct sources")
    previous = {key(r): r for r in read_jsonl(args.skills)} if args.skills else {}
    done = {key(r) for r in read_jsonl(args.output)} if args.output.exists() else set()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def teach(item):
        messages = messages_for(item["compacted"], item.get("previous_skill"))
        skill = generate(messages, api=args.api, model=args.model, temperature=0, max_tokens=args.max_tokens)
        return {**item, "skill": skill, "skill_name": parse_skill(skill)["name"], "generated_by": args.model}

    with args.output.open("a", encoding="utf-8") as out, ThreadPoolExecutor(args.concurrency) as pool:
        for source in sources:
            items = list(load_source(source))
            if not items or len({item.get("target_model") for item in items}) != 1:
                raise ValueError(f"Expected one executor per nonempty source: {source['name']}")
            rows = list(revision_pairs(items, previous)) if args.skills else items
            if not rows:
                raise ValueError(f"No matching trajectories for {source['name']}")
            pending = [row for row in rows if key(row) not in done]
            for result in pool.map(teach, pending):
                print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
            print(f"{source['name']}: wrote {len(pending)} of {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
