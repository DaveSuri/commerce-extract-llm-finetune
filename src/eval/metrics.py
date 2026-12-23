"""Strict evaluation metrics: Schema Validity, Field-level F1, Hallucination Rate, and Cost."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from src.schema import CommerceExtraction


NULLABLE_PATHS = (
    ("product_name",),
    ("brand",),
    ("sku_or_order_id",),
    ("price", "amount"),
    ("price", "currency"),
)

SCALAR_PATHS = (
    ("product_name",),
    ("brand",),
    ("sku_or_order_id",),
    ("category",),
    ("price", "amount"),
    ("price", "currency"),
    ("overall_sentiment",),
    ("action_required",),
    ("urgency",),
)

# USD per 1M tokens (input / output)
PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "qwen2.5-7b-selfhosted-l40s": (0.08, 0.08),
    "qwen2.5-7b-base": (0.08, 0.08),
    "qwen2.5-7b-sft": (0.08, 0.08),
    "qwen2.5-7b-sft-dpo": (0.08, 0.08),
}


def _get_nested(obj: dict[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = obj
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _normalize_scalar(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().lower()
    if isinstance(val, float):
        return round(val, 2)
    return val


@dataclass
class SampleEval:
    schema_valid: bool
    exact_match: bool
    scalar_correct: int
    scalar_total: int
    aspect_tp: int
    aspect_fp: int
    aspect_fn: int
    hallucinations: int
    nullable_gt_count: int


def evaluate_prediction(raw_pred: str, ground_truth: dict[str, Any]) -> SampleEval:
    """Evaluate a single raw model output string against ground truth."""
    try:
        parsed_json = json.loads(raw_pred.strip())
        validated = CommerceExtraction.model_validate(parsed_json)
        pred_dict = validated.model_dump()
        schema_valid = True
    except (json.JSONDecodeError, ValidationError, TypeError):
        return SampleEval(
            schema_valid=False,
            exact_match=False,
            scalar_correct=0,
            scalar_total=len(SCALAR_PATHS),
            aspect_tp=0,
            aspect_fp=0,
            aspect_fn=len(ground_truth.get("aspects", [])),
            hallucinations=0,
            nullable_gt_count=sum(1 for p in NULLABLE_PATHS if _get_nested(ground_truth, p) is None),
        )

    scalar_correct = 0
    for path in SCALAR_PATHS:
        if _normalize_scalar(_get_nested(pred_dict, path)) == _normalize_scalar(_get_nested(ground_truth, path)):
            scalar_correct += 1

    gt_aspects = {(a["aspect"].strip().lower(), a["sentiment"]) for a in ground_truth.get("aspects", [])}
    pred_aspects = {(a["aspect"].strip().lower(), a["sentiment"]) for a in pred_dict.get("aspects", [])}

    tp = len(gt_aspects & pred_aspects)
    fp = len(pred_aspects - gt_aspects)
    fn = len(gt_aspects - pred_aspects)

    hallucinations = 0
    nullable_gt_count = 0
    for path in NULLABLE_PATHS:
        if _get_nested(ground_truth, path) is None:
            nullable_gt_count += 1
            if _get_nested(pred_dict, path) is not None:
                hallucinations += 1

    exact_match = (scalar_correct == len(SCALAR_PATHS)) and (fp == 0) and (fn == 0)
    return SampleEval(
        schema_valid=schema_valid,
        exact_match=exact_match,
        scalar_correct=scalar_correct,
        scalar_total=len(SCALAR_PATHS),
        aspect_tp=tp,
        aspect_fp=fp,
        aspect_fn=fn,
        hallucinations=hallucinations,
        nullable_gt_count=nullable_gt_count,
    )


def aggregate_metrics(
    samples: list[SampleEval],
    model_key: str,
    input_tokens: int,
    output_tokens: int,
) -> dict[str, Any]:
    """Compute dataset-level metrics and estimated cost per 1M tokens."""
    n = max(len(samples), 1)
    schema_validity = sum(s.schema_valid for s in samples) / n
    exact_match = sum(s.exact_match for s in samples) / n
    scalar_acc = sum(s.scalar_correct for s in samples) / max(sum(s.scalar_total for s in samples), 1)

    tp = sum(s.aspect_tp for s in samples)
    fp = sum(s.aspect_fp for s in samples)
    fn = sum(s.aspect_fn for s in samples)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    aspect_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    hallucination_rate = sum(s.hallucinations for s in samples) / max(sum(s.nullable_gt_count for s in samples), 1)

    in_rate, out_rate = PRICING_PER_1M.get(model_key, (0.10, 0.10))
    total_tokens = max(input_tokens + output_tokens, 1)
    blended_cost_per_1m = ((input_tokens * in_rate) + (output_tokens * out_rate)) / total_tokens

    return {
        "model": model_key,
        "samples": len(samples),
        "schema_validity_pct": round(schema_validity * 100, 2),
        "exact_match_pct": round(exact_match * 100, 2),
        "scalar_field_acc_pct": round(scalar_acc * 100, 2),
        "aspect_f1_pct": round(aspect_f1 * 100, 2),
        "hallucination_rate_pct": round(hallucination_rate * 100, 2),
        "est_cost_per_1m_tokens_usd": round(blended_cost_per_1m, 4),
    }
