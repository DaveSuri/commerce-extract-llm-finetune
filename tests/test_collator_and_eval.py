"""Unit tests for assistant-only loss masking, schema validation, and eval metrics."""

from __future__ import annotations

import json
from pathlib import Path

from src.data.generate_dataset import generate_splits
from src.data.build_dpo_pairs import build_dpo_from_eval_or_train
from src.eval.metrics import evaluate_prediction
from src.eval.run_eval import run_evaluation
from src.schema import CommerceExtraction


def test_schema_and_eval_exact_match() -> None:
    gt = {
        "product_name": "Merino Wool Crewneck Sweater",
        "brand": None,
        "sku_or_order_id": None,
        "category": "apparel",
        "price": {"amount": 85.0, "currency": "USD"},
        "overall_sentiment": "mixed",
        "aspects": [{"aspect": "quality", "sentiment": "positive", "confidence": 0.91}],
        "action_required": True,
        "urgency": "medium",
    }
    CommerceExtraction.model_validate(gt)
    res = evaluate_prediction(json.dumps(gt), gt)
    assert res.schema_valid is True
    assert res.exact_match is True
    assert res.hallucinations == 0


def test_eval_catches_hallucination_and_markdown_fence() -> None:
    gt = {
        "product_name": "USB-C GaN 100W Charger",
        "brand": None,
        "sku_or_order_id": None,
        "category": "electronics",
        "price": {"amount": None, "currency": None},
        "overall_sentiment": "negative",
        "aspects": [{"aspect": "quality", "sentiment": "negative", "confidence": 0.88}],
        "action_required": True,
        "urgency": "high",
    }
    hallucinated = dict(gt, brand="FakeBrand", sku_or_order_id="SKU-9999")
    res = evaluate_prediction(json.dumps(hallucinated), gt)
    assert res.schema_valid is True
    assert res.exact_match is False
    assert res.hallucinations == 2

    fenced = f"```json\n{json.dumps(gt)}\n```"
    res_fenced = evaluate_prediction(fenced, gt)
    assert res_fenced.schema_valid is False


def test_end_to_end_data_dpo_and_mock_eval(tmp_path: Path) -> None:
    data_dir = tmp_path / "processed"
    counts = generate_splits(data_dir, train_size=30, val_size=10, test_size=15, seed=7)
    assert counts == {"train": 30, "val": 10, "test": 15}

    dpo_path = data_dir / "dpo_pairs.jsonl"
    n_pairs = build_dpo_from_eval_or_train(data_dir / "train.jsonl", dpo_path, max_pairs=20, seed=7)
    assert n_pairs == 20

    summary = run_evaluation(
        test_file=data_dir / "test.jsonl",
        backend="mock",
        model_key="qwen2.5-7b-sft-dpo",
        limit=15,
        mock_tier=0.9,
    )
    assert summary["samples"] == 15
    assert 0.0 <= summary["schema_validity_pct"] <= 100.0
    assert summary["est_cost_per_1m_tokens_usd"] > 0


def test_assistant_only_collator_if_torch_installed() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    from src.training.collator import AssistantOnlyDataCollator

    # Template = [99, 100]; prompt before template must be masked as -100
    collator = AssistantOnlyDataCollator(pad_token_id=0, response_template_ids=[99, 100])
    batch = collator(
        [
            {"input_ids": [1, 2, 99, 100, 10, 11, 12], "attention_mask": [1, 1, 1, 1, 1, 1, 1]},
            {"input_ids": [3, 99, 100, 20], "attention_mask": [1, 1, 1, 1]},
        ]
    )
    assert batch["input_ids"].shape == (2, 7)
    assert torch.equal(batch["labels"][0], torch.tensor([-100, -100, -100, -100, 10, 11, 12]))
    assert torch.equal(batch["labels"][1], torch.tensor([-100, -100, -100, 20, -100, -100, -100]))
