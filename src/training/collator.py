"""Custom PyTorch DataCollator implementing assistant-only cross-entropy loss masking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch


@dataclass
class AssistantOnlyDataCollator:
    """Pads variable-length sequences and masks non-assistant tokens with -100.

    Only tokens strictly *after* the last occurrence of ``response_template_ids``
    (and non-padding tokens) contribute to the causal LM cross-entropy loss.
    """

    pad_token_id: int
    response_template_ids: Sequence[int]
    ignore_index: int = -100

    def __post_init__(self) -> None:
        if not self.response_template_ids:
            raise ValueError("response_template_ids must be a non-empty token sequence.")
        self._template = list(self.response_template_ids)

    def _find_response_start(self, seq: list[int]) -> int | None:
        """Return index immediately after the last match of response_template_ids."""
        t_len = len(self._template)
        last_match: int | None = None
        for idx in range(len(seq) - t_len + 1):
            if seq[idx : idx + t_len] == self._template:
                last_match = idx + t_len
        return last_match

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for feat in features:
            ids = list(feat["input_ids"])
            attn = list(feat.get("attention_mask", [1] * len(ids)))
            pad_len = max_len - len(ids)

            labels = [self.ignore_index] * len(ids)
            resp_start = self._find_response_start(ids)
            if resp_start is not None:
                for pos in range(resp_start, len(ids)):
                    if attn[pos] == 1:
                        labels[pos] = ids[pos]

            batch_input_ids.append(ids + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(attn + [0] * pad_len)
            batch_labels.append(labels + [self.ignore_index] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }
