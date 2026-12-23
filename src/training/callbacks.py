"""Custom TrainerCallback for GPU memory, gradient norm, and token throughput telemetry."""

from __future__ import annotations

import time
from typing import Any

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments


class SystemMetricsCallback(TrainerCallback):
    """Logs peak CUDA VRAM, tokens/sec, and step timing to Trainer/W&B."""

    def __init__(self, seq_len_key: str = "num_input_tokens_seen") -> None:
        self._step_start: float | None = None
        self._last_tokens: int = 0
        self._seq_len_key = seq_len_key

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self._step_start = time.perf_counter()

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if logs is None:
            return

        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            alloc_gb = torch.cuda.memory_allocated() / (1024**3)
            logs["sys/cuda_max_memory_gb"] = round(peak_gb, 3)
            logs["sys/cuda_allocated_gb"] = round(alloc_gb, 3)

        now = time.perf_counter()
        if self._step_start is not None:
            elapsed = max(now - self._step_start, 1e-6)
            total_tokens = int(getattr(state, self._seq_len_key, 0) or 0)
            delta_tokens = max(total_tokens - self._last_tokens, 0)
            if delta_tokens > 0:
                logs["sys/tokens_per_sec"] = round(delta_tokens / elapsed, 2)
                self._last_tokens = total_tokens
            self._step_start = now
