"""
Django Ninja API Router for Real-Time Fraud Scoring (Block 4).

Exposes:
- `GET /health`: Lightweight liveness probe for Docker/load balancers.
- `POST /score`: Single-transaction scoring endpoint with missingness flag
  extraction, deterministic baseline log-odds scoring, and latency tracking.
"""

from __future__ import annotations

import math
import time
from ninja import NinjaAPI

from src.api.schemas import (
    RiskDecision,
    TransactionScoreRequest,
    TransactionScoreResponse,
)

api = NinjaAPI(
    title="Fraud Risk Scoring API",
    version="1.0.0",
    description="Real-time imbalanced fraud classification service.",
)

# Fallback median matching Block 2 (`src/data/validate.py`) until trained artifacts load
DEFAULT_MEDIAN_DISTANCE_KM = 12.5


def _baseline_logit_probability(payload: TransactionScoreRequest) -> tuple[float, int, int]:
    """
    Day 1 parametric baseline aligned with Block 3's `statsmodels.Logit` structure.
    Will be replaced on Days 4–5 by serialized LightGBM / ONNX PyTorch inference.
    """
    distance_missing = 1 if payload.distance_from_home_km is None else 0
    ip_risk_missing = 1 if payload.ip_risk_score is None else 0

    distance = (
        DEFAULT_MEDIAN_DISTANCE_KM
        if payload.distance_from_home_km is None
        else payload.distance_from_home_km
    )
    ip_risk = 0.0 if payload.ip_risk_score is None else payload.ip_risk_score

    is_night = 1.0 if 0 <= payload.timestamp.hour <= 4 else 0.0
    is_high_risk_cat = (
        1.0 if payload.merchant_category in ("electronics", "digital_goods") else 0.0
    )

    logit = (
        -6.15
        + 0.85 * math.log1p(payload.amount / 100.0)
        + 1.35 * is_night
        + 0.95 * is_high_risk_cat
        + 0.42 * max(0, payload.tx_count_1h - 2)
        + 0.015 * min(distance, 200.0)
        + 3.10 * (ip_risk**2)
        - 0.0006 * payload.account_age_days
    )
    prob = 1.0 / (1.0 + math.exp(-logit))
    return round(prob, 6), distance_missing, ip_risk_missing


def _map_decision(prob: float) -> RiskDecision:
    """Convert raw fraud probability into operational payment actions."""
    if prob >= 0.75:
        return "decline"
    if prob >= 0.25:
        return "review"
    return "approve"


@api.get("/health")
def health_check(request) -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "model_version": "baseline-logit-v1"}


@api.post("/score", response=TransactionScoreResponse)
def score_transaction(
    request, payload: TransactionScoreRequest
) -> TransactionScoreResponse:
    """Validate payload, compute fraud probability, and return risk decision."""
    start_ns = time.perf_counter_ns()

    prob, distance_missing, ip_risk_missing = _baseline_logit_probability(payload)
    decision = _map_decision(prob)

    elapsed_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)

    return TransactionScoreResponse(
        tx_id=payload.tx_id,
        fraud_probability=prob,
        decision=decision,
        model_version="baseline-logit-v1",
        distance_missing=distance_missing,
        ip_risk_missing=ip_risk_missing,
        latency_ms=elapsed_ms,
    )
