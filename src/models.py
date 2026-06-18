"""
models.py
---------
Pydantic data models used throughout the pipeline.
"""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field


class Facet(BaseModel):
    facet_id: int
    facet_name: str
    category: str
    subcategory: str
    description: str
    polarity: str          # "positive" | "negative" | "neutral"
    low_label: str
    high_label: str
    scoring_rubric: str
    keywords: str
    is_scoreable: bool


class ConversationTurn(BaseModel):
    role: str              # "system" | "user" | "assistant"
    content: str


class ScoredFacet(BaseModel):
    facet_id: int
    facet_name: str
    category: str
    score: int = Field(..., ge=1, le=5)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: Optional[str] = None


class EvalResult(BaseModel):
    conversation_id: str
    turns: list[ConversationTurn]
    scores: list[ScoredFacet]
    model_used: str
    total_facets_scored: int
    metadata: dict = Field(default_factory=dict)
