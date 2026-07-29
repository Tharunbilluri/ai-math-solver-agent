"""Application configuration.

Centralised, typed settings loaded from environment variables (and an optional
``.env`` file) using ``pydantic-settings``. Import :func:`get_settings` anywhere
you need configuration; it is cached so the ``.env`` file is parsed only once.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Strongly-typed application settings.

    Field names map to environment variables case-insensitively, so the field
    ``openai_api_key`` is populated from ``OPENAI_API_KEY``.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- LLM provider ----
    # "openai" (default) or "ollama" for a free local model.
    llm_provider: str = Field(default="openai", description="'openai' or 'ollama'.")
    openai_api_key: str = Field(default="", description="OpenAI API key.")
    llm_model: str = Field(default="gpt-4.1", description="Chat model name.")
    llm_temperature: float = Field(default=0.0, description="Sampling temperature.")
    openai_base_url: str | None = Field(
        default=None, description="Optional OpenAI-compatible base URL."
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434", description="Ollama server URL."
    )
    # When False, explanations use a fast template instead of a second LLM call
    # (big speed win for local models).
    explain_with_llm: bool = Field(default=True)

    # ---- Application ----
    app_name: str = Field(default="AI Math Solver Agent")
    app_version: str = Field(default="0.1.0")
    log_level: str = Field(default="INFO")
    assets_dir: str = Field(default="assets", description="Where plots are written.")

    # ---- API server ----
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)

    # ---- Streamlit client ----
    api_base_url: str = Field(default="http://localhost:8000")

    @property
    def llm_configured(self) -> bool:
        """True when an LLM backend is usable (enables the LLM-backed agent)."""
        if self.llm_provider.lower() == "ollama":
            return True  # local model needs no API key
        return bool(self.openai_api_key)


@lru_cache
def get_settings() -> Settings:
    """Return a cached :class:`Settings` instance."""
    return Settings()
