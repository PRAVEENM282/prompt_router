"""Pydantic models for backend API."""

from __future__ import annotations

import os
from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4096)
    session_id: Optional[str] = None
    model: str = Field(default_factory=lambda: os.getenv("ROUTER_MODEL", "gpt-4o-mini"))


class ChatResponse(BaseModel):
    session_id: str
    intent: str
    confidence: float
    response: str
    cached: bool = False


class AnalyticsResponse(BaseModel):
    total_requests: int
    intent_counts: dict[str, int]
    avg_confidence: float
    recent_entries: list[dict]


class HealthResponse(BaseModel):
    status: str
    model: str
    cache_size: int

