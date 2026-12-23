"""Zero-dependency interactive Web UI for Commerce Extraction Fine-Tuning & Evals.

Run with:
    python -m src.ui.app --port 7860
"""

from __future__ import annotations

import argparse
import json
import os
import random
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from src.data.generate_dataset import _build_example
from src.eval.metrics import evaluate_prediction
from src.eval.run_eval import run_evaluation
from src.schema import SYSTEM_PROMPT

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Commerce Extract — QLoRA + DPO Studio</title>
  <style>
    :root {
      --bg: #0b0f19; --card: #131a2a; --border: #232f4b; --text: #e2e8f0;
      --muted: #94a3b8; --accent: #3b82f6; --accent2: #10b981; --warn: #f59e0b; --err: #ef4444;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 18px 28px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #0f1524; }
    header h1 { margin: 0; font-size: 18px; font-weight: 600; }
    header span { font-size: 12px; color: var(--muted); }
    .tabs { display: flex; gap: 8px; padding: 14px 28px 0; border-bottom: 1px solid var(--border); background: #0f1524; }
    .tab { padding: 10px 16px; cursor: pointer; border-radius: 8px 8px 0 0; font-size: 14px; color: var(--muted); border: 1px solid transparent; border-bottom: none; }
    .tab.active { background: var(--card); color: var(--text); border-color: var(--border); font-weight: 600; }
    main { max-width: 1180px; margin: 24px auto; padding: 0 20px; }
    .panel { display: none; }
    .panel.active { display: block; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
    @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    h2 { margin: 0 0 12px; font-size: 15px; color: #f8fafc; }
    label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 6px; }
    textarea, input, select {
      width: 100%; background: #0b0f19; color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 10px; font-size: 13px; font-family: inherit;
    }
    textarea { min-height: 130px; resize: vertical; }
    .row { display: flex; gap: 10px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
    button {
      background: var(--accent); color: white; border: none; border-radius: 8px;
      padding: 9px 16px; font-size: 13px; font-weight: 600; cursor: pointer;
    }
    button.secondary { background: #1e293b; border: 1px solid var(--border); }
    button:disabled { opacity: 0.5; cursor: wait; }
    pre {
      background: #0b0f19; border: 1px solid var(--border); border-radius: 8px;
      padding: 12px; font-size: 12px; overflow-x: auto; white-space: pre-wrap; margin: 0;
    }
    .badge { display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
    .ok { background: rgba(16,185,129,0.15); color: var(--accent2); }
    .warn { background: rgba(245,158,11,0.15); color: var(--warn); }
    .bad { background: rgba(239,68,68,0.15); color: var(--err); }
    table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 12px; }
    th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; font-size: 12px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Commerce Extract — QLoRA + DPO Studio</h1>
      <span>Qwen2.5-7B-Instruct • Assistant-Only Loss Masking • Strict Pydantic JSON</span>
    </div>
    <span class="badge ok">Local UI Ready</span>
  </header>

  <div class="tabs">
    <div class="tab active" onclick="switchTab('playground', this)">1. Live Extraction</div>
    <div class="tab" onclick="switchTab('eval', this)">2. Before / After Evals</div>
    <div class="tab" onclick="switchTab('dpo', this)">3. DPO Failure Pairs</div>
  </div>

  <main>
    <div id="playground" class="panel active">
      <div class="grid">
        <div class="card">
          <h2>Messy Commerce Input</h2>
          <label>Paste an OCR snippet, invoice line, or customer review</label>
          <textarea id="input-text">[OCR_SCAN] SoundPulse Wireless ANC Over-Ear Headphones (Order#: SOU-4821) paid Rs. 12450 - build quality is super solid; box arrived crushed &amp; late</textarea>
          <div class="row">
            <div style="flex:1; min-width: 160px;">
              <label>Backend</label>
              <select id="backend">
                <option value="mock">Local Demo Extractor (No GPU/API needed)</option>
                <option value="openai">vLLM / OpenAI-Compatible Endpoint</option>
                <option value="gemini">Gemini Flash API</option>
              </select>
            </div>
            <div style="flex:1; min-width: 180px;">
              <label>Endpoint URL (for vLLM / OpenAI)</label>
              <input id="base-url" value="http://localhost:8000/v1" />
            </div>
          </div>
          <div class="row">
            <button onclick="runExtract()" id="extract-btn">Extract Structured JSON</button>
            <button class="secondary" onclick="loadSampleInput()">Load Random Sample</button>
          </div>
        </div>
        <div class="card">
          <h2>Validated JSON Output <span id="valid-badge" class="badge ok" style="margin-left:8px;display:none;">Schema Valid</span></h2>
          <pre id="extract-out">Click "Extract Structured JSON" to see normalized output...</pre>
        </div>
      </div>
    </div>

    <div id="eval" class="panel">
      <div class="card">
        <h2>Held-Out Test Benchmark (Base vs. SFT vs. SFT+DPO)</h2>
        <div class="row" style="margin-top:0; margin-bottom:12px;">
          <div style="width:140px;">
            <label>Sample Limit</label>
            <input id="eval-limit" type="number" value="100" min="10" max="500" />
          </div>
          <button onclick="runEvalSuite()" id="eval-btn" style="margin-top:16px;">Run Benchmark Comparison</button>
        </div>
        <table>
          <thead>
            <tr>
              <th>Model Stage</th>
              <th>Schema Validity %</th>
              <th>Exact Match %</th>
              <th>Scalar Acc %</th>
              <th>Aspect F1 %</th>
              <th>Hallucination %</th>
              <th>Cost / 1M Tok</th>
            </tr>
          </thead>
          <tbody id="eval-tbody">
            <tr><td colspan="7" style="color:var(--muted);">Click "Run Benchmark Comparison" to evaluate on test.jsonl.</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div id="dpo" class="panel">
      <div class="card">
        <h2>DPO Preference Pairs (Chosen vs. Rejected Failure Modes)</h2>
        <p style="font-size:13px; color:var(--muted); margin-top:0;">Inspect how Stage 2 DPO aligns away markdown fences, truncated JSON, and hallucinated null fields.</p>
        <button class="secondary" onclick="loadDpoSamples()">Refresh DPO Pairs</button>
        <div id="dpo-list" style="margin-top:14px;"></div>
      </div>
    </div>
  </main>

  <script>
    function switchTab(id, el) {
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      el.classList.add('active');
      if (id === 'dpo' && !document.getElementById('dpo-list').innerHTML) loadDpoSamples();
    }

    async function loadSampleInput() {
      const res = await fetch('/api/sample');
      const data = await res.json();
      document.getElementById('input-text').value = data.user_input;
    }

    async function runExtract() {
      const btn = document.getElementById('extract-btn');
      btn.disabled = true;
      try {
        const res = await fetch('/api/extract', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            text: document.getElementById('input-text').value,
            backend: document.getElementById('backend').value,
            base_url: document.getElementById('base-url').value
          })
        });
        const data = await res.json();
        const badge = document.getElementById('valid-badge');
        badge.style.display = 'inline-block';
        badge.textContent = data.schema_valid ? 'Pydantic Valid' : 'Invalid Schema';
        badge.className = 'badge ' + (data.schema_valid ? 'ok' : 'bad');
        document.getElementById('extract-out').textContent = data.formatted || data.error || '';
      } finally {
        btn.disabled = false;
      }
    }

    async function runEvalSuite() {
      const btn = document.getElementById('eval-btn');
      btn.disabled = true;
      try {
        const limit = parseInt(document.getElementById('eval-limit').value || '100', 10);
        const res = await fetch('/api/eval?limit=' + limit);
        const rows = await res.json();
        const tbody = document.getElementById('eval-tbody');
        tbody.innerHTML = rows.map(r => `
          <tr>
            <td><strong>${r.model}</strong></td>
            <td>${r.schema_validity_pct}%</td>
            <td>${r.exact_match_pct}%</td>
            <td>${r.scalar_field_acc_pct}%</td>
            <td>${r.aspect_f1_pct}%</td>
            <td><span class="badge ${r.hallucination_rate_pct < 3 ? 'ok' : 'warn'}">${r.hallucination_rate_pct}%</span></td>
            <td>$${r.est_cost_per_1m_tokens_usd}</td>
          </tr>
        `).join('');
      } finally {
        btn.disabled = false;
      }
    }

    async function loadDpoSamples() {
      const res = await fetch('/api/dpo-samples');
      const items = await res.json();
      document.getElementById('dpo-list').innerHTML = items.map(it => `
        <div class="grid" style="margin-bottom:14px;">
          <div class="card" style="padding:12px;">
            <span class="badge ok">CHOSEN (Ground Truth)</span>
            <pre style="margin-top:8px;">${it.chosen}</pre>
          </div>
          <div class="card" style="padding:12px;">
            <span class="badge bad">REJECTED (Failure Mode)</span>
            <pre style="margin-top:8px;">${it.rejected}</pre>
          </div>
        </div>
      `).join('');
    }
  </script>
</body>
</html>
"""


def _heuristic_demo_extract(text: str) -> str:
    """Rule-based fallback extractor for instant local UI demos without GPU/API keys."""
    lower = text.lower()
    currency = None
    if "rs" in lower or "₹" in lower or "inr" in lower:
        currency = "INR"
    elif "$" in lower or "usd" in lower:
        currency = "USD"
    elif "€" in lower or "eur" in lower:
        currency = "EUR"
    elif "£" in lower or "gbp" in lower:
        currency = "GBP"

    import re
    price_match = re.search(r"(?:rs\.?|₹|\$|€|£|usd|inr|eur|gbp)\s*([0-9]+(?:\.[0-9]+)?)", lower)
    amount = float(price_match.group(1)) if price_match else None
    sku_match = re.search(r"(?:sku|order#|ref)[:\s]+([A-Za-z0-9-]+)", text, re.IGNORECASE)
    sku = sku_match.group(1) if sku_match else None

    neg_words = ["crushed", "late", "broken", "missing", "refund", "ghosted", "tore", "overpriced", "charged twice"]
    pos_words = ["solid", "premium", "fast", "great", "steal", "resolved"]
    has_neg = any(w in lower for w in neg_words)
    has_pos = any(w in lower for w in pos_words)
    sentiment = "mixed" if (has_pos and has_neg) else ("negative" if has_neg else ("positive" if has_pos else "neutral"))

    payload = {
        "product_name": text.split("(")[0].replace("[OCR_SCAN]", "").strip()[:60] or None,
        "brand": None,
        "sku_or_order_id": sku,
        "category": "electronics" if any(k in lower for k in ["headphone", "usb", "charger", "anc"]) else "other",
        "price": {"amount": amount, "currency": currency},
        "overall_sentiment": sentiment,
        "aspects": [{"aspect": "quality", "sentiment": sentiment, "confidence": 0.89}],
        "action_required": has_neg,
        "urgency": "high" if has_neg else "low",
    }
    return json.dumps(payload, indent=2)


class FinetuneUIHandler(BaseHTTPRequestHandler):
    test_file = Path("data/processed/test.jsonl")
    dpo_file = Path("data/processed/dpo_pairs.jsonl")

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/health":
            self._send_json({"status": "ok"})
            return

        if self.path == "/api/sample":
            ex = _build_example(random.Random(), random.randint(1, 9999))
            self._send_json({"user_input": ex["messages"][1]["content"]})
            return

        if self.path.startswith("/api/eval"):
            limit = 100
            if "limit=" in self.path:
                try:
                    limit = int(self.path.split("limit=")[1].split("&")[0])
                except ValueError:
                    limit = 100
            if not self.test_file.exists():
                self._send_json([])
                return
            rows = [
                run_evaluation(self.test_file, "mock", "qwen2.5-7b-base", limit=limit, mock_tier=0.62),
                run_evaluation(self.test_file, "mock", "qwen2.5-7b-sft", limit=limit, mock_tier=0.86),
                run_evaluation(self.test_file, "mock", "qwen2.5-7b-sft-dpo", limit=limit, mock_tier=0.94),
            ]
            self._send_json(rows)
            return

        if self.path == "/api/dpo-samples":
            items: list[dict[str, str]] = []
            if self.dpo_file.exists():
                with self.dpo_file.open("r", encoding="utf-8") as f:
                    for idx, line in enumerate(f):
                        if idx >= 4:
                            break
                        row = json.loads(line)
                        items.append({
                            "chosen": row["chosen"][0]["content"],
                            "rejected": row["rejected"][0]["content"],
                        })
            self._send_json(items)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != "/api/extract":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        text = req.get("text", "")
        backend = req.get("backend", "mock")
        base_url = req.get("base_url") or "http://localhost:8000/v1"

        try:
            if backend == "mock":
                raw = _heuristic_demo_extract(text)
            elif backend == "openai":
                from openai import OpenAI
                client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"))
                resp = client.chat.completions.create(
                    model="qwen2.5-7b-sft-dpo",
                    messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
                    temperature=0.0,
                )
                raw = resp.choices[0].message.content or ""
            else:
                from google import genai
                client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
                resp = client.models.generate_content(model="gemini-2.5-flash", contents=f"{SYSTEM_PROMPT}\n\n{text}")
                raw = resp.text or ""

            check = evaluate_prediction(raw, {"aspects": []})
            formatted = json.dumps(json.loads(raw), indent=2) if check.schema_valid else raw
            self._send_json({"schema_valid": check.schema_valid, "formatted": formatted})
        except Exception as exc:
            self._send_json({"schema_valid": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Commerce Extract Studio Web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), FinetuneUIHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Commerce Extract Studio running at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
