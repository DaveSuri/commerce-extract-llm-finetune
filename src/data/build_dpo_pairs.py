"""Build DPO preference pairs (chosen vs. rejected) from model failure cases."""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any


def corrupt_prediction(ground_truth: dict[str, Any], rng: random.Random) -> str:
    """Synthesize realistic LLM failure modes when mining rejected DPO samples."""
    mode = rng.choice(["markdown_fence", "hallucinate_null", "wrong_urgency", "broken_json"])
    bad = copy.deepcopy(ground_truth)

    if mode == "markdown_fence":
        return f"```json\n{json.dumps(bad, indent=2)}\n```"

    if mode == "hallucinate_null":
        if bad.get("sku_or_order_id") is None:
            bad["sku_or_order_id"] = f"SKU-{rng.randint(10000, 99999)}"
        elif bad.get("brand") is None:
            bad["brand"] = "GenericBrand"
        else:
            bad["price"] = {"amount": 99.99, "currency": "USD"}
        return json.dumps(bad)

    if mode == "wrong_urgency":
        bad["action_required"] = not bad["action_required"]
        bad["urgency"] = "low" if bad["urgency"] in {"high", "critical"} else "critical"
        return json.dumps(bad)

    # broken_json: truncated trailing brace
    raw = json.dumps(bad)
    return raw[:-2]


def build_dpo_from_eval_or_train(
    input_jsonl: Path,
    output_jsonl: Path,
    predictions_jsonl: Path | None = None,
    max_pairs: int = 800,
    seed: int = 42,
) -> int:
    """Create DPO pairs from actual failed predictions if provided, else synthetic hard negatives."""
    rng = random.Random(seed)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    pred_by_id: dict[str, str] = {}
    if predictions_jsonl and predictions_jsonl.exists():
        with predictions_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if not row.get("is_exact_match", False):
                    pred_by_id[row["id"]] = row["raw_prediction"]

    written = 0
    with input_jsonl.open("r", encoding="utf-8") as fin, output_jsonl.open("w", encoding="utf-8") as fout:
        for line in fin:
            if written >= max_pairs:
                break
            row = json.loads(line)
            msgs = row["messages"]
            prompt_msgs = msgs[:2]
            chosen = msgs[2]["content"]

            if row["id"] in pred_by_id:
                rejected = pred_by_id[row["id"]]
            elif not pred_by_id:
                rejected = corrupt_prediction(row["ground_truth"], rng)
            else:
                continue

            if rejected.strip() == chosen.strip():
                continue

            fout.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "prompt": prompt_msgs,
                        "chosen": [{"role": "assistant", "content": chosen}],
                        "rejected": [{"role": "assistant", "content": rejected}],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DPO preference pairs from model failures.")
    parser.add_argument("--input-jsonl", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--predictions-jsonl", type=Path, default=None)
    parser.add_argument("--output-jsonl", type=Path, default=Path("data/processed/dpo_pairs.jsonl"))
    parser.add_argument("--max-pairs", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    count = build_dpo_from_eval_or_train(
        input_jsonl=args.input_jsonl,
        output_jsonl=args.output_jsonl,
        predictions_jsonl=args.predictions_jsonl,
        max_pairs=args.max_pairs,
        seed=args.seed,
    )
    print(f"Wrote {count} DPO preference pairs to {args.output_jsonl}")


if __name__ == "__main__":
    main()
