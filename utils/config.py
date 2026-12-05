"""Configuration and secrets management for PayPilot AI.

Supports local .env files and Streamlit Community Cloud st.secrets
without ever exposing API keys in code, UI, or logs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Load local .env if present (paypilot_ai/.env first, then parent .env for local convenience)
for env_candidate in (BASE_DIR / ".env", BASE_DIR.parent / ".env"):
    if env_candidate.exists():
        load_dotenv(env_candidate, override=False)


def _get_secret(key: str, default: str = "") -> str:
    """Read configuration from environment variables or Streamlit secrets."""
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val

    try:
        import streamlit as st

        if key in st.secrets:
            val = str(st.secrets[key]).strip()
            if val:
                return val
    except Exception:
        # Running outside Streamlit or no secrets.toml present
        pass

    return default


@dataclass(frozen=True)
class AppConfig:
    """Application runtime configuration."""

    llm_provider: str
    deepseek_api_key: str
    deepseek_base_url: str
    deepseek_model: str
    groq_api_key: str
    groq_model: str
    openai_api_key: str
    openai_base_url: str
    openai_model: str
    embedding_model: str
    chroma_persist_dir: str
    chunk_size: int
    chunk_overlap: int

    @property
    def active_provider(self) -> str:
        """Resolve the active LLM provider based on preference and available keys."""
        preferred = self.llm_provider.lower()
        if preferred == "deepseek" and self.deepseek_api_key:
            return "deepseek"
        if preferred == "groq" and self.groq_api_key:
            return "groq"
        if preferred == "openai" and self.openai_api_key:
            return "openai"

        # Auto-fallback to whichever key is configured
        if self.deepseek_api_key:
            return "deepseek"
        if self.groq_api_key:
            return "groq"
        if self.openai_api_key:
            return "openai"
        return "demo"

    @property
    def active_model_name(self) -> str:
        """Return the model name for the active provider."""
        provider = self.active_provider
        if provider == "deepseek":
            return self.deepseek_model
        if provider == "groq":
            return self.groq_model
        if provider == "openai":
            return self.openai_model
        return "demo-synthetic-mode"

    @property
    def is_live_llm_available(self) -> bool:
        """Return True if a live LLM provider key is configured."""
        return self.active_provider != "demo"


def load_config() -> AppConfig:
    """Load and return the current AppConfig."""
    default_chroma = str(BASE_DIR / "chroma_db")
    return AppConfig(
        llm_provider=_get_secret("LLM_PROVIDER", "deepseek"),
        deepseek_api_key=_get_secret("DEEPSEEK_API_KEY", ""),
        deepseek_base_url=_get_secret("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        deepseek_model=_get_secret("MODEL_NAME", "deepseek-chat"),
        groq_api_key=_get_secret("GROQ_API_KEY", ""),
        groq_model=_get_secret("GROQ_MODEL_NAME", "llama-3.3-70b-versatile"),
        openai_api_key=_get_secret("OPENAI_API_KEY", ""),
        openai_base_url=_get_secret("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        openai_model=_get_secret("OPENAI_MODEL_NAME", "gpt-4o-mini"),
        embedding_model=_get_secret("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        chroma_persist_dir=_get_secret("CHROMA_PERSIST_DIR", default_chroma),
        chunk_size=int(_get_secret("CHUNK_SIZE", "800") or "800"),
        chunk_overlap=int(_get_secret("CHUNK_OVERLAP", "150") or "150"),
    )


def get_llm(temperature: float = 0.0, max_tokens: int = 1600, provider_override: str | None = None) -> Any | None:
    """Return an initialized LangChain ChatModel, or None if no API key is configured."""
    cfg = load_config()
    provider = (provider_override or cfg.active_provider).lower()

    if provider == "deepseek" and cfg.deepseek_api_key:
        from langchain_deepseek import ChatDeepSeek

        return ChatDeepSeek(
            model=cfg.deepseek_model,
            api_key=cfg.deepseek_api_key,
            api_base=cfg.deepseek_base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=2,
        )

    if provider == "groq" and cfg.groq_api_key:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=cfg.groq_model,
            api_key=cfg.groq_api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=2,
        )

    if provider == "openai" and cfg.openai_api_key:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=cfg.openai_model,
            api_key=cfg.openai_api_key,
            base_url=cfg.openai_base_url,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=2,
        )

    return None


def get_provider_status(provider_override: str | None = None) -> dict[str, Any]:
    """Return safe, non-sensitive provider status for UI display."""
    cfg = load_config()
    active = (provider_override or cfg.active_provider).lower()
    if active == "deepseek" and not cfg.deepseek_api_key:
        active = "demo"
    elif active == "groq" and not cfg.groq_api_key:
        active = "demo"
    elif active == "openai" and not cfg.openai_api_key:
        active = "demo"

    model_map = {
        "deepseek": cfg.deepseek_model,
        "groq": cfg.groq_model,
        "openai": cfg.openai_model,
        "demo": "demo-synthetic-mode",
    }
    return {
        "provider": active,
        "model": model_map.get(active, "demo-synthetic-mode"),
        "live_llm": active != "demo",
        "available_providers": [
            p
            for p, has_key in [
                ("deepseek", bool(cfg.deepseek_api_key)),
                ("groq", bool(cfg.groq_api_key)),
                ("openai", bool(cfg.openai_api_key)),
            ]
            if has_key
        ],
    }
