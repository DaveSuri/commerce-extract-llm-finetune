"""Evaluate Base, SFT, SFT+DPO, and Frontier API baselines on the held-out test set."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

from src.data.build_dpo_pairs import corrupt_prediction
from src.eval.metrics import aggregate_metrics, evaluate_prediction


def _load_test_set(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def _predict_mock(row: dict[str, Any], rng: random.Random, quality_tier: float) -> tuple[str, int, int]:
    """Deterministic local dry-run predictor for CI/testing without GPU/API keys."""
    gt_str = row["messages"][2]["content"]
    raw_pred = gt_str if rng.random() < quality_tier else corrupt_prediction(row["ground_truth"], rng)
    in_tok = max(len(row["messages"][1]["content"]) // 4, 20)
    out_tok = max(len(raw_pred) // 4, 30)
    return raw_pred, in_tok, out_tok


def _predict_openai_compat(
    row: dict[str, Any],
    model_name: str,
    base_url: str | None = None,
) -> tuple[str, int, int]:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    resp = client.chat.completions.create(
        model=model_name,
        messages=row["messages"][:2],
        temperature=0.0,
        max_tokens=512,
    )
    text = resp.choices[0].message.content or ""
    usage = resp.usage
    return text, (usage.prompt_tokens if usage else 0), (usage.completion_tokens if usage else 0)


def _predict_gemini(row: dict[str, Any], model_name: str) -> tuple[str, int, int]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    sys_msg = row["messages"][0]["content"]
    usr_msg = row["messages"][1]["content"]
    resp = client.models.generate_content(
        model=model_name,
        contents=usr_msg,
        config=types.GenerateContentConfig(
            system_instruction=sys_msg,
            temperature=0.0,
            max_output_tokens=512,
        ),
    )
    text = resp.text or ""
    meta = resp.usage_metadata
    in_tok = getattr(meta, "prompt_token_count", 0) or 0
    out_tok = getattr(meta, "candidates_token_count", 0) or 0
    return text, in_tok, out_tok


def run_evaluation(
    test_file: Path,
    backend: str,
    model_key: str,
    output_predictions: Path | None = None,
    base_url: str | None = None,
    limit: int | None = None,
    mock_tier: float = 0.92,
) -> dict[str, Any]:
    rows = _load_test_set(test_file, limit=limit)
    rng = random.Random(42)

    samples = []
    total_in = 0
    total_out = 0

    if output_predictions:
        output_predictions.parent.mkdir(parents=True, exist_ok=True)
        pred_f = output_predictions.open("w", encoding="utf-8")
    else:
        pred_f = None

    try:
        for row in rows:
            if backend == "mock":
                raw_pred, in_tok, out_tok = _predict_mock(row, rng, quality_tier=mock_tier)
            elif backend == "openai":
                raw_pred, in_tok, out_tok = _predict_openai_compat(row, model_key, base_url=base_url)
            elif backend == "gemini":
                raw_pred, in_tok, out_tok = _predict_gemini(row, model_key)
            else:
                raise ValueError(f"Unsupported backend: {backend}")

            res = evaluate_prediction(raw_pred, row["ground_truth"])
            samples.append(res)
            total_in += in_tok
            total_out += out_tok

            if pred_f:
                pred_f.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "raw_prediction": raw_pred,
                            "schema_valid": res.schema_valid,
                            "is_exact_match": res.exact_match,
                            "hallucinations": res.hallucinations,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if pred_f:
            pred_f.close()

    return aggregate_metrics(samples, model_key=model_key, input_tokens=total_in, output_tokens=total_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run held-out evaluation benchmark.")
    parser.add_argument("--test-file", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--backend", choices=["mock", "openai", "gemini"], default="mock")
    parser.add_argument("--model-key", type=str, default="qwen2.5-7b-sft-dpo")
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible URL (e.g. vLLM http://localhost:8000/v1)")
    parser.add_argument("--output-predictions", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mock-tier", type=float, default=0.92)
    args = parser.parse_args()

    summary = run_evaluation(
        test_file=args.test_file,
        backend=args.backend,
        model_key=args.model_key,
        output_predictions=args.output_predictions,
        base_url=args.base_url,
        limit=args.limit,
        mock_tier=args.mock_tier,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
