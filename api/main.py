"""FastAPI application exposing the math agent over REST.

Endpoints:
    POST /solve    - solve a single problem
    POST /chat     - conversational turn with history
    GET  /health   - liveness probe
    GET  /version  - app/model metadata
    GET  /assets/{filename} - serve generated plot PNGs
"""
from __future__ import annotations

import os
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from agent.math_agent import MathAgent
from config import get_settings
from models.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    SolveRequest,
    SolveResponse,
    VersionResponse,
)
from utils.logger import get_logger

logger = get_logger(__name__)


@lru_cache
def get_agent() -> MathAgent:
    """Provide a process-wide agent (dependency-injected into routes)."""
    return MathAgent()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="AI Math Solver Agent — natural-language math via tool-using LLM.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/version", response_model=VersionResponse, tags=["system"])
    def version() -> VersionResponse:
        return VersionResponse(
            name=settings.app_name,
            version=settings.app_version,
            model=settings.llm_model,
            llm_configured=settings.llm_configured,
        )

    @app.post("/solve", response_model=SolveResponse, tags=["solve"])
    def solve(req: SolveRequest, agent: MathAgent = Depends(get_agent)) -> SolveResponse:
        try:
            return agent.solve(req.problem)
        except Exception as exc:  # noqa: BLE001
            logger.exception("solve failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/chat", response_model=ChatResponse, tags=["chat"])
    def chat(req: ChatRequest, agent: MathAgent = Depends(get_agent)) -> ChatResponse:
        try:
            return agent.chat(req.message, req.history)
        except Exception as exc:  # noqa: BLE001
            logger.exception("chat failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/assets/{filename}", tags=["system"])
    def get_asset(filename: str) -> FileResponse:
        # Prevent path traversal; only serve files from the assets directory.
        safe = os.path.basename(filename)
        path = os.path.join(settings.assets_dir, safe)
        if not os.path.isfile(path):
            raise HTTPException(status_code=404, detail="Asset not found.")
        return FileResponse(path, media_type="image/png")

    return app


app = create_app()
