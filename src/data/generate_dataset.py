"""Generate curated train/val/test JSONL datasets of messy commerce inputs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from src.schema import AspectSignal, CommerceExtraction, PriceInfo, SYSTEM_PROMPT


CATALOG_POOL: list[dict[str, Any]] = [
    {"product": "Merino Wool Crewneck Sweater", "brand": "NordKnit", "category": "apparel", "price_range": (45.0, 140.0)},
    {"product": "Wireless ANC Over-Ear Headphones", "brand": "SoundPulse", "category": "electronics", "price_range": (79.0, 299.0)},
    {"product": "Cast Iron Dutch Oven 5Qt", "brand": "HearthCraft", "category": "home_kitchen", "price_range": (55.0, 185.0)},
    {"product": "Niacinamide 10% Barrier Serum", "brand": "DermaPure", "category": "beauty", "price_range": (14.0, 48.0)},
    {"product": "Single Origin Arabica Beans 1kg", "brand": "RoastLab", "category": "grocery", "price_range": (18.0, 42.0)},
    {"product": "USB-C GaN 100W Charger", "brand": "VoltEdge", "category": "electronics", "price_range": (29.0, 75.0)},
    {"product": "Linen Relaxed Chino Trousers", "brand": "ThreadMill", "category": "apparel", "price_range": (38.0, 110.0)},
    {"product": "Stainless Espresso Burr Grinder", "brand": "CremaPro", "category": "home_kitchen", "price_range": (89.0, 240.0)},
    {"product": "Mineral SPF 50 Matte Fluid", "brand": "SunShield", "category": "beauty", "price_range": (19.0, 39.0)},
    {"product": "Ergonomic Laptop Riser Aluminum", "brand": "DeskForge", "category": "other", "price_range": (25.0, 68.0)},
]

CURRENCIES = [
    ("USD", ["$", "USD ", "US$"]),
    ("INR", ["Rs.", "Rs ", "₹", "INR "]),
    ("EUR", ["€", "EUR "]),
    ("GBP", ["£", "GBP "]),
]

ASPECT_TEMPLATES = {
    "quality": {
        "positive": ["build quality is super solid", "feels premium out of the box", "stitching and finish are top notch"],
        "negative": ["stopped working after 2 days", "cheap plastic feel, cracked on arrival", "material tore on first wash"],
        "neutral": ["quality is average for the segment", "nothing special, does the job"],
    },
    "shipping": {
        "positive": ["arrived next day", "super fast dispatch", "delivered 2 days early"],
        "negative": ["stuck in transit for 11 days", "box arrived crushed & late", "wrong address dropoff, still missing"],
        "neutral": ["standard 5-day shipping", "arrived on the expected date"],
    },
    "pricing": {
        "positive": ["great value for money", "steal at this price"],
        "negative": ["overpriced for what you get", "charged twice on my card!"],
        "neutral": ["fairly priced", "about market rate"],
    },
    "sizing": {
        "positive": ["true to size, fits great"],
        "negative": ["runs way too small, need XL exchange", "dimensions don't match listing"],
        "neutral": ["fit is slightly loose"],
    },
    "support": {
        "positive": ["cs team resolved it in 10 mins"],
        "negative": ["support ghosted my ticket #441", "no reply on refund request"],
        "neutral": ["waiting on agent callback"],
    },
}


def _inject_ocr_noise(text: str, rng: random.Random) -> str:
    """Simulate messy OCR, typos, and irregular whitespace."""
    if rng.random() < 0.35:
        text = text.replace("l", "1", 1) if "l" in text else text
    if rng.random() < 0.35:
        text = text.replace("O", "0", 1) if "O" in text else text
    if rng.random() < 0.4:
        text = "  ".join(text.split()) + " \n"
    if rng.random() < 0.25:
        text = text.upper()
    return text


def _build_example(rng: random.Random, idx: int) -> dict[str, Any]:
    item = rng.choice(CATALOG_POOL)
    include_brand = rng.random() < 0.72
    include_sku = rng.random() < 0.55
    include_price = rng.random() < 0.68
    include_product = rng.random() < 0.90

    sku = f"{item['brand'][:3].upper()}-{rng.randint(1000, 9999)}" if include_sku else None
    brand = item["brand"] if include_brand else None
    product_name = item["product"] if include_product else None

    if include_price:
        curr_code, symbols = rng.choice(CURRENCIES)
        amount = round(rng.uniform(*item["price_range"]), 2)
        if curr_code == "INR":
            amount = round(amount * 83.0, 0)
        price_str = f"{rng.choice(symbols)}{amount:g}"
        price_obj = PriceInfo(amount=amount, currency=curr_code)
    else:
        price_str = None
        price_obj = PriceInfo(amount=None, currency=None)

    # Sample 1 to 3 aspect signals
    chosen_aspects = rng.sample(list(ASPECT_TEMPLATES.keys()), k=rng.randint(1, 3))
    aspect_signals: list[AspectSignal] = []
    snippets: list[str] = []

    for asp in chosen_aspects:
        sent = rng.choices(["positive", "negative", "neutral"], weights=[0.42, 0.42, 0.16])[0]
        phrase = rng.choice(ASPECT_TEMPLATES[asp][sent])
        snippets.append(phrase)
        aspect_signals.append(
            AspectSignal(
                aspect=asp,
                sentiment=sent,
                confidence=round(rng.uniform(0.78, 0.97), 2),
            )
        )

    sentiments = {a.sentiment for a in aspect_signals}
    if sentiments == {"positive"}:
        overall = "positive"
    elif sentiments == {"negative"}:
        overall = "negative"
    elif "positive" in sentiments and "negative" in sentiments:
        overall = "mixed"
    elif "negative" in sentiments:
        overall = "negative"
    elif "positive" in sentiments:
        overall = "positive"
    else:
        overall = "neutral"

    has_negative = "negative" in sentiments
    action_required = has_negative and (
        any(w in " ".join(snippets).lower() for w in ["refund", "exchange", "crushed", "stopped working", "missing", "charged twice", "ghosted", "tore"])
        or rng.random() < 0.35
    )

    if any(w in " ".join(snippets).lower() for w in ["charged twice", "missing", "ghosted"]):
        urgency = "critical" if action_required else "high"
    elif action_required:
        urgency = rng.choice(["medium", "high"])
    elif has_negative:
        urgency = "medium"
    else:
        urgency = "low"

    # Assemble messy input text
    parts = []
    if rng.random() < 0.5:
        parts.append(rng.choice(["[OCR_SCAN]", "FWD: Customer Ticket", "INVOICE_LINE:", "REVIEW #8841", "Marketplace Msg:"]))
    if product_name:
        parts.append(f"{brand + ' ' if brand else ''}{product_name}")
    elif brand:
        parts.append(f"Item from {brand}")
    if sku:
        parts.append(f"({rng.choice(['SKU', 'Order#', 'Ref'])}: {sku})")
    if price_str:
        parts.append(f"paid {price_str}")
    parts.append("- " + "; ".join(snippets))

    raw_input = _inject_ocr_noise(" ".join(parts), rng)

    target = CommerceExtraction(
        product_name=product_name,
        brand=brand,
        sku_or_order_id=sku,
        category=item["category"],
        price=price_obj,
        overall_sentiment=overall,
        aspects=aspect_signals,
        action_required=action_required,
        urgency=urgency,
    )

    return {
        "id": f"ex_{idx:05d}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": raw_input},
            {"role": "assistant", "content": target.model_dump_json()},
        ],
        "ground_truth": target.model_dump(),
    }


def generate_splits(
    output_dir: Path,
    train_size: int = 2500,
    val_size: int = 300,
    test_size: int = 500,
    seed: int = 42,
) -> dict[str, int]:
    """Generate deterministic train/val/test JSONL files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    counts = {"train": train_size, "val": val_size, "test": test_size}

    idx = 0
    for split_name, size in counts.items():
        path = output_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for _ in range(size):
                record = _build_example(rng, idx)
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                idx += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate commerce extraction dataset splits.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-size", type=int, default=2500)
    parser.add_argument("--val-size", type=int, default=300)
    parser.add_argument("--test-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    counts = generate_splits(
        output_dir=args.output_dir,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    print(f"Generated dataset splits in {args.output_dir}: {counts}")


if __name__ == "__main__":
    main()
