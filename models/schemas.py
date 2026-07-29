"""Pydantic models shared across tools, services, the agent, and the API."""
from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ProblemType(StrEnum):
    """High-level category a math problem is routed to."""

    ARITHMETIC = "arithmetic"
    ALGEBRA = "algebra"
    CALCULUS = "calculus"
    MATRIX = "matrix"
    STATISTICS = "statistics"
    PLOTTING = "plotting"
    UNKNOWN = "unknown"


class ToolResult(BaseModel):
    """Structured output every tool returns.

    Tools never raise across the boundary; failures are reported via
    ``success=False`` and ``error`` so the agent can explain gracefully.
    """

    tool: str = Field(description="Name of the tool that produced this result.")
    success: bool = True
    result: str | None = Field(default=None, description="Primary answer.")
    steps: list[str] = Field(default_factory=list, description="Worked steps.")
    latex: str | None = Field(default=None, description="LaTeX of the answer.")
    image_path: str | None = Field(default=None, description="Path to a plot PNG.")
    extra: dict[str, Any] = Field(default_factory=dict, description="Aux data.")
    error: str | None = Field(default=None)


# --------------------------------------------------------------------------- #
# API request / response models
# --------------------------------------------------------------------------- #
class SolveRequest(BaseModel):
    problem: str = Field(min_length=1, description="Natural-language math problem.")


class SolveResponse(BaseModel):
    problem: str
    problem_type: ProblemType
    tool: str | None = None
    result: str | None = None
    steps: list[str] = Field(default_factory=list)
    explanation: str | None = None
    latex: str | None = None
    image_path: str | None = None
    success: bool = True
    error: str | None = None


class ChatMessage(BaseModel):
    role: str = Field(description="'user' or 'assistant'.")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    problem_type: ProblemType
    tool: str | None = None
    image_path: str | None = None
    steps: list[str] = Field(default_factory=list)
    history: list[ChatMessage] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str = "ok"
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class VersionResponse(BaseModel):
    name: str
    version: str
    model: str
    llm_configured: bool
