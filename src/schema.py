"""Domain schema for messy commerce & review structured extraction."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


AspectSentiment = Literal["positive", "negative", "neutral", "mixed"]
UrgencyLevel = Literal["low", "medium", "high", "critical"]


class PriceInfo(BaseModel):
    """Normalized monetary amount extracted from noisy text."""

    amount: Optional[float] = Field(
        default=None,
        description="Numeric price value, or null if not explicitly present in the input.",
    )
    currency: Optional[str] = Field(
        default=None,
        description="ISO 4217 currency code (e.g. USD, INR, EUR, GBP), or null if absent.",
    )

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = v.strip().upper()
        return v if len(v) == 3 and v.isalpha() else None


class AspectSignal(BaseModel):
    """Single aspect-level sentiment and evidence span."""

    aspect: str = Field(
        description="Canonical aspect category (e.g. shipping, quality, pricing, sizing, support, packaging)."
    )
    sentiment: AspectSentiment
    confidence: float = Field(ge=0.0, le=1.0)


class CommerceExtraction(BaseModel):
    """Strict output schema for messy product listings, invoices, and customer reviews."""

    product_name: Optional[str] = Field(
        default=None,
        description="Normalized product title without promotional noise, or null if not stated.",
    )
    brand: Optional[str] = Field(
        default=None,
        description="Brand or manufacturer name if explicitly mentioned, else null.",
    )
    sku_or_order_id: Optional[str] = Field(
        default=None,
        description="Alphanumeric SKU, invoice ID, or order reference if present, else null.",
    )
    category: Literal[
        "apparel",
        "electronics",
        "home_kitchen",
        "beauty",
        "grocery",
        "other",
    ] = Field(description="Primary product category.")
    price: PriceInfo = Field(default_factory=PriceInfo)
    overall_sentiment: AspectSentiment
    aspects: list[AspectSignal] = Field(
        default_factory=list,
        description="Aspect-level sentiment signals explicitly supported by the input text.",
    )
    action_required: bool = Field(
        description="True if input implies a refund, replacement, damaged item, or support escalation."
    )
    urgency: UrgencyLevel = Field(
        description="Operational urgency level based on defects, chargebacks, or delivery failure."
    )


SYSTEM_PROMPT = """You are a precision structured-data extraction engine for messy commerce inputs (OCR snippets, noisy catalog entries, invoices, and customer reviews).
Extract information strictly into a single valid JSON object matching this schema:
{
  "product_name": string | null,
  "brand": string | null,
  "sku_or_order_id": string | null,
  "category": "apparel" | "electronics" | "home_kitchen" | "beauty" | "grocery" | "other",
  "price": {"amount": number | null, "currency": string (3-letter ISO) | null},
  "overall_sentiment": "positive" | "negative" | "neutral" | "mixed",
  "aspects": [{"aspect": string, "sentiment": "positive" | "negative" | "neutral" | "mixed", "confidence": number (0..1)}],
  "action_required": boolean,
  "urgency": "low" | "medium" | "high" | "critical"
}
Rules:
1. Never hallucinate fields not present in the input; use null when absent.
2. Normalize currencies (e.g., Rs./₹ -> INR, $ -> USD, € -> EUR, £ -> GBP).
3. Output ONLY valid JSON with no markdown fences or extra commentary."""
