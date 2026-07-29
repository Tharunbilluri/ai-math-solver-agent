"""LLM factory.

Encapsulates construction of the chat model so the rest of the app depends on
an abstraction, not on ``langchain_openai`` directly (dependency inversion).
"""
from __future__ import annotations

from typing import Any

from config import Settings, get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class LLMNotConfiguredError(RuntimeError):
    """Raised when an LLM is requested but no API key is configured."""


def build_llm(settings: Settings | None = None, **overrides: Any):
    """Construct a chat model from settings.

    Returns a ``ChatOllama`` when ``LLM_PROVIDER=ollama`` (a free local model),
    otherwise a ``ChatOpenAI``. Provider imports are deferred so unit tests that
    never touch the LLM don't require the dependency to be importable.

    Raises:
        LLMNotConfiguredError: if the OpenAI provider is selected with no API key.
    """
    settings = settings or get_settings()
    provider = settings.llm_provider.lower()

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs: dict[str, Any] = {
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "base_url": settings.ollama_base_url,
        }
        kwargs.update(overrides)
        logger.info(
            "Building Ollama LLM: model=%s base_url=%s",
            kwargs["model"],
            settings.ollama_base_url,
        )
        return ChatOllama(**kwargs)

    if not settings.llm_configured:
        raise LLMNotConfiguredError(
            "OPENAI_API_KEY is not set. Configure it in your environment or .env, "
            "or set LLM_PROVIDER=ollama to use a local model."
        )

    from langchain_openai import ChatOpenAI

    kwargs = {
        "model": settings.llm_model,
        "temperature": settings.llm_temperature,
        "api_key": settings.openai_api_key,
    }
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    kwargs.update(overrides)

    logger.info("Building LLM: model=%s temperature=%s", kwargs["model"], kwargs["temperature"])
    return ChatOpenAI(**kwargs)
