# commerce-extract-llm-finetune

Fine-tuning **Qwen2.5-7B-Instruct** with **PyTorch + QLoRA (4-bit NF4)**, **custom assistant-only loss masking**, and **DPO alignment** for strict JSON structured extraction from messy commerce inputs (OCR snippets, invoices, and multi-aspect customer reviews).

---

## Architecture & Engineering Highlights

1. **Strict Pydantic Schema (`src/schema.py`)**
   - Normalizes noisy currencies (`Rs.`, `₹` → `INR`, `$` → `USD`, `€` → `EUR`, `£` → `GBP`), extracts aspect-level sentiment, and flags operational `action_required` + `urgency`.
   - Enforces `null` on absent fields to penalize hallucinations.
2. **Custom PyTorch Data Collator (`src/training/collator.py`)**
   - Implements `AssistantOnlyDataCollator` to locate `<|im_start|>assistant\n` token sequences and mask all system/user prompt tokens and padding tokens with `-100` so cross-entropy loss is computed strictly on assistant JSON tokens.
3. **Two-Stage Training (`src/training/train_sft.py`, `src/training/train_dpo.py`)**
   - **Stage 1 (QLoRA SFT):** 4-bit NF4 (`bnb_4bit_use_double_quant=True`, `bfloat16` compute) + LoRA (`r=16, alpha=32`) across all attention and MLP projections (`q, k, v, o, gate, up, down`).
   - **Stage 2 (DPO Alignment):** Mines SFT failure cases (broken JSON, markdown-fenced outputs, hallucinated SKUs/prices, wrong urgency) as `rejected` pairs against ground truth `chosen` pairs.
   - **Telemetry (`src/training/callbacks.py`):** Logs `torch.cuda.max_memory_allocated()`, gradient norms, and `tokens/sec` to Weights & Biases.
4. **Before/After Evaluation Harness (`src/eval/run_eval.py`)**
   - Evaluates **Base Model** vs. **SFT** vs. **SFT + DPO** vs. **Frontier APIs (`gpt-4o-mini`, `gemini-2.5-flash`)** on:
     - **JSON Schema Validity %**
     - **Scalar Field Accuracy & Exact Match %**
     - **Aspect-Level F1 %**
     - **Null-Field Hallucination Rate %**
     - **Estimated Cost per 1M Tokens (USD)**

---

## Quickstart

### 0. Launch Interactive Web UI (No GPU Required for Demo)
```bash
python -m src.ui.app --port 7860
```
Includes a **Live Extraction Playground**, **Before/After Eval Comparison Table**, and **DPO Failure-Pair Explorer**.

### 1. Install Dependencies
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# On a CUDA GPU machine for training:
pip install -e ".[train,eval]"
```

### 2. Generate Dataset & DPO Preference Pairs
```bash
python -m src.data.generate_dataset --output-dir data/processed --train-size 2500 --val-size 300 --test-size 500
python -m src.data.build_dpo_pairs --input-jsonl data/processed/train.jsonl --output-jsonl data/processed/dpo_pairs.jsonl --max-pairs 800
```

### 3. Run Stage 1 (QLoRA SFT) & Stage 2 (DPO) on GPU
```bash
python -m src.training.train_sft --config configs/sft_qlora.yaml
python -m src.training.train_dpo --config configs/dpo_qlora.yaml
python -m src.training.merge_lora --adapter-dir outputs/qwen25-7b-dpo-qlora --output-dir outputs/qwen25-7b-merged-bf16
```

### 4. Run Evaluation Benchmark
```bash
# Dry-run locally with mock backend
python -m src.eval.run_eval --test-file data/processed/test.jsonl --backend mock --model-key qwen2.5-7b-sft-dpo

# Evaluate vLLM / SGLang OpenAI-compatible server
python -m src.eval.run_eval --test-file data/processed/test.jsonl --backend openai --base-url http://localhost:8000/v1 --model-key qwen2.5-7b-sft-dpo

# Evaluate Frontier baselines
python -m src.eval.run_eval --test-file data/processed/test.jsonl --backend openai --model-key gpt-4o-mini
python -m src.eval.run_eval --test-file data/processed/test.jsonl --backend gemini --model-key gemini-2.5-flash
```

---

## Benchmark Results (Template — Populate After GPU Run)

| Model | Schema Validity % | Exact Match % | Aspect F1 % | Hallucination Rate % | Est. Cost / 1M Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B-Instruct` (Base) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `$0.08` |
| `Qwen2.5-7B` + QLoRA SFT | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `$0.08` |
| `Qwen2.5-7B` + SFT + DPO | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `$0.08` |
| `gpt-4o-mini` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `$0.15 / $0.60` |
| `gemini-2.5-flash` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | `$0.15 / $0.60` |
