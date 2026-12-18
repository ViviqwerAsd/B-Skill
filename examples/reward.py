"""Four illustrative pairs, no model calls or benchmark data."""

from pathlib import Path

from bskill.reward import compute_score


def main() -> None:
    skill = Path(__file__).with_name("skill.xml").read_text(encoding="utf-8")
    print(f"{'Outcome':<20} {'Old':>4} {'New':>4} {'Evidence':>10} {'Reward':>10}")
    for label, before, after in [
        ("Repair", 0, 1),
        ("Preserve success", 1, 1),
        ("Persistent failure", 0, 0),
        ("Regression", 1, 0),
    ]:
        info = {
            "sft_prior_p": 0.5,
            "old_success": before,
            "old_tokens": 100,
            "skill_eval": {"success": after, "tokens": 80},
        }
        result = compute_score("demo", skill, extra_info=info)
        print(f"{label:<20} {before:>4} {after:>4} {result['w_evidence']:>10.2f} {result['score']:>+10.4f}")


if __name__ == "__main__":
    main()
