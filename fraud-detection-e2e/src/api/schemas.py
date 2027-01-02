"""
Pydantic v2 Request & Response Schemas for the Fraud Scoring API.

Enforces strict boundary validation before any payload reaches feature
transformation or model inference:
1. Rejects non-positive or absurdly large transaction amounts.
2. Enforces closed vocabularies (`Literal`) for `merchant_category` and `device_type`.
3. Rejects future timestamps (clock-skew / replay protection) and NaN/Inf floats.
4. Supports nullable `distance_from_home_km` and `ip_risk_score` so the API
   computes the exact same `*_missing` flags used during training.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from ninja import Schema
from pydantic import Field, field_validator

# Match the exact closed vocabularies from Block 2 (`src/data/validate.py`)
MerchantCategory = Literal[
    "grocery",
    "electronics",
    "travel",
    "dining",
    "digital_goods",
    "utilities",
]
DeviceType = Literal["mobile_ios", "mobile_android", "web", "pos"]
RiskDecision = Literal["approve", "review", "decline"]


class TransactionScoreRequest(Schema):
    """Inbound payload for single-transaction real-time fraud scoring."""

    tx_id: str = Field(
        ...,
        min_length=4,
        max_length=64,
        pattern=r"^TX_[A-Za-z0-9_-]+$",
        description="Unique transaction identifier starting with 'TX_'.",
    )
    timestamp: datetime = Field(
        ...,
        description="ISO-8601 transaction timestamp (timezone-aware recommended).",
    )
    user_id: int = Field(..., ge=10_000, le=65_000)
    amount: float = Field(..., gt=0.0, le=1_000_000.0, allow_inf_nan=False)
    merchant_category: MerchantCategory
    device_type: DeviceType
    account_age_days: int = Field(..., ge=1)
    tx_count_1h: int = Field(..., ge=0)

    # Nullable fields mirror raw ingestion where MAR/MNAR missingness occurs
    distance_from_home_km: float | None = Field(
        default=None, ge=0.0, allow_inf_nan=False
    )
    ip_risk_score: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )

    @field_validator("timestamp")
    @classmethod
    def reject_future_timestamps(cls, value: datetime) -> datetime:
        """
        Prevent future-dated payloads from corrupting rolling velocity windows.
        Normalizes naive timestamps to UTC before comparing against current UTC time.
        """
        now_utc = datetime.now(timezone.utc)
        ts_utc = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        if ts_utc > now_utc:
            raise ValueError("Transaction timestamp cannot be in the future.")
        return ts_utc


class TransactionScoreResponse(Schema):
    """Outbound risk assessment returned to the payment gateway."""

    tx_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    decision: RiskDecision
    model_version: str
    distance_missing: int = Field(..., ge=0, le=1)
    ip_risk_missing: int = Field(..., ge=0, le=1)
    latency_ms: float = Field(..., ge=0.0)
