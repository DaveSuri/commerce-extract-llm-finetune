"""Stage 1: QLoRA (4-bit NF4) Supervised Fine-Tuning with assistant-only loss masking."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

from src.training.callbacks import SystemMetricsCallback
from src.training.collator import AssistantOnlyDataCollator


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def tokenize_chat_dataset(
    dataset: Any,
    tokenizer: Any,
    max_seq_len: int,
) -> Any:
    """Apply chat template and truncate to max_seq_len."""

    def _tokenize(example: dict[str, Any]) -> dict[str, Any]:
        rendered = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        encoded = tokenizer(
            rendered,
            truncation=True,
            max_length=max_seq_len,
            padding=False,
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }

    return dataset.map(_tokenize, remove_columns=dataset.column_names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QLoRA SFT training.")
    parser.add_argument("--config", type=Path, default=Path("configs/sft_qlora.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_id = cfg["model_id"]

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation=cfg.get("attn_implementation", "sdpa"),
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=cfg["lora"]["target_modules"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    raw_ds = load_dataset(
        "json",
        data_files={
            "train": cfg["data"]["train_file"],
            "validation": cfg["data"]["val_file"],
        },
    )
    max_seq_len = cfg["training"]["max_seq_len"]
    train_ds = tokenize_chat_dataset(raw_ds["train"], tokenizer, max_seq_len)
    val_ds = tokenize_chat_dataset(raw_ds["validation"], tokenizer, max_seq_len)

    # Qwen2.5 assistant header: "<|im_start|>assistant\n"
    response_template = cfg.get("response_template", "<|im_start|>assistant\n")
    response_template_ids = tokenizer.encode(response_template, add_special_tokens=False)
    collator = AssistantOnlyDataCollator(
        pad_token_id=tokenizer.pad_token_id,
        response_template_ids=response_template_ids,
    )

    t_cfg = cfg["training"]
    training_args = TrainingArguments(
        output_dir=t_cfg["output_dir"],
        num_train_epochs=t_cfg["epochs"],
        per_device_train_batch_size=t_cfg["per_device_batch_size"],
        per_device_eval_batch_size=t_cfg["per_device_batch_size"],
        gradient_accumulation_steps=t_cfg["grad_accum_steps"],
        learning_rate=float(t_cfg["learning_rate"]),
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        report_to=t_cfg.get("report_to", ["wandb"]),
        run_name=t_cfg.get("run_name", "qwen2.5-7b-qlora-sft"),
        remove_unused_columns=False,
        include_num_input_tokens_seen=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[SystemMetricsCallback()],
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    trainer.train()
    trainer.save_model(t_cfg["output_dir"])
    tokenizer.save_pretrained(t_cfg["output_dir"])


if __name__ == "__main__":
    main()
