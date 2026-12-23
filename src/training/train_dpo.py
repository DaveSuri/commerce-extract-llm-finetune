"""Stage 2: Direct Preference Optimization (DPO) on failure cases from SFT."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

from src.training.callbacks import SystemMetricsCallback


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QLoRA DPO alignment.")
    parser.add_argument("--config", type=Path, default=Path("configs/dpo_qlora.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_model_id = cfg["model_id"]
    sft_adapter_dir = cfg["sft_adapter_dir"]

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, sft_adapter_dir, is_trainable=True)

    dpo_ds = load_dataset("json", data_files={"train": cfg["data"]["dpo_file"]})["train"]
    split = dpo_ds.train_test_split(test_size=0.1, seed=42)

    t_cfg = cfg["training"]
    dpo_args = DPOConfig(
        output_dir=t_cfg["output_dir"],
        beta=float(t_cfg.get("beta", 0.1)),
        num_train_epochs=t_cfg["epochs"],
        per_device_train_batch_size=t_cfg["per_device_batch_size"],
        gradient_accumulation_steps=t_cfg["grad_accum_steps"],
        learning_rate=float(t_cfg["learning_rate"]),
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        max_length=t_cfg["max_seq_len"],
        max_prompt_length=t_cfg["max_prompt_len"],
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        report_to=t_cfg.get("report_to", ["wandb"]),
        run_name=t_cfg.get("run_name", "qwen2.5-7b-qlora-dpo"),
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # PEFT adapter acts as implicit reference when disabled
        args=dpo_args,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        processing_class=tokenizer,
        callbacks=[SystemMetricsCallback()],
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    trainer.train()
    trainer.save_model(t_cfg["output_dir"])
    tokenizer.save_pretrained(t_cfg["output_dir"])


if __name__ == "__main__":
    main()
