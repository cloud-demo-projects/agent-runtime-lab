from __future__ import annotations

import math
import os
from dataclasses import dataclass


class ConfigurationError(ValueError):
    pass


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc
    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than zero")
    return value


def _float(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number") from exc
    if not math.isfinite(value) or value < 0:
        raise ConfigurationError(f"{name} must be a finite, non-negative number")
    return value


@dataclass(frozen=True)
class Settings:
    ai_provider: str
    ai_model: str
    ai_vision_model: str
    openai_api_key: str
    azure_openai_api_key: str
    azure_openai_endpoint: str
    azure_openai_api_version: str
    ollama_base_url: str
    auth_mode: str
    local_user_id: str
    state_backend: str
    cosmos_endpoint: str
    cosmos_key: str
    cosmos_database: str
    cosmos_checkpoints_container: str
    cosmos_history_container: str
    history_ttl_seconds: int
    allowed_origins: str
    max_json_bytes: int
    max_image_bytes: int
    agent_enabled: bool
    web_search_enabled: bool
    allowed_tools: frozenset[str]
    search_max_results: int
    search_result_chars: int
    max_agent_steps: int
    max_agent_seconds: int
    max_agent_tokens: int
    max_completion_tokens: int
    max_tool_calls: int
    max_tool_timeout_seconds: int
    max_context_messages: int
    ai_cost_budget_usd: float
    input_cost_per_million_tokens: float
    output_cost_per_million_tokens: float
    applicationinsights_connection_string: str
    otel_console_exporter: bool


def load_settings() -> Settings:
    provider = os.getenv("AI_PROVIDER", "ollama").strip().lower()
    if provider not in {"azure_openai", "openai", "ollama"}:
        raise ConfigurationError(
            "AI_PROVIDER must be one of: azure_openai, openai, ollama"
        )

    model_defaults = {
        "azure_openai": os.getenv("AZURE_OPENAI_DEPLOYMENT", "").strip(),
        "openai": os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        "ollama": os.getenv("OLLAMA_MODEL", "llama3.2:1b").strip(),
    }
    model = os.getenv("AI_MODEL", model_defaults[provider]).strip()
    if not model:
        raise ConfigurationError(f"AI_MODEL is required for provider {provider}")
    vision_model = os.getenv("AI_VISION_MODEL", model).strip()
    if not vision_model:
        raise ConfigurationError("AI_VISION_MODEL cannot be empty")

    azure_key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
    azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    azure_api_version = os.getenv(
        "AZURE_OPENAI_API_VERSION", "2024-05-01-preview"
    ).strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if provider == "azure_openai" and not (
        azure_key and azure_endpoint and azure_api_version
    ):
        raise ConfigurationError(
            "Azure OpenAI requires AZURE_OPENAI_API_KEY, "
            "AZURE_OPENAI_ENDPOINT, and AZURE_OPENAI_API_VERSION"
        )
    if provider == "openai" and not openai_key:
        raise ConfigurationError("OpenAI requires OPENAI_API_KEY")

    environment = os.getenv("AZURE_FUNCTIONS_ENVIRONMENT", "Production").lower()
    auth_mode = os.getenv(
        "AUTH_MODE",
        "development" if environment in {"development", "local"} else "entra_easy_auth",
    ).strip().lower()
    if auth_mode not in {"development", "entra_easy_auth"}:
        raise ConfigurationError("AUTH_MODE must be development or entra_easy_auth")
    if auth_mode == "development" and environment not in {"development", "local"}:
        raise ConfigurationError(
            "AUTH_MODE=development is only allowed in Development or Local environments"
        )

    state_default = "memory" if environment in {"development", "local"} else "cosmos"
    state_backend = os.getenv("STATE_BACKEND", state_default).strip().lower()
    if state_backend not in {"memory", "cosmos"}:
        raise ConfigurationError("STATE_BACKEND must be memory or cosmos")

    cosmos_endpoint = os.getenv("COSMOS_ENDPOINT", "").strip()
    if state_backend == "cosmos" and not cosmos_endpoint:
        raise ConfigurationError("COSMOS_ENDPOINT is required when STATE_BACKEND=cosmos")

    web_search_enabled = _bool("ENABLE_WEB_SEARCH", False)
    allowed_tools = frozenset(
        item.strip().lower()
        for item in os.getenv(
            "ALLOWED_TOOLS", "web_search" if web_search_enabled else ""
        ).split(",")
        if item.strip()
    )
    unsupported_tools = allowed_tools - {"web_search"}
    if unsupported_tools:
        raise ConfigurationError(
            f"Unsupported ALLOWED_TOOLS entries: {', '.join(sorted(unsupported_tools))}"
        )
    if not web_search_enabled:
        allowed_tools = frozenset()

    input_rate = _float("AI_INPUT_COST_PER_MILLION_TOKENS", 0)
    output_rate = _float("AI_OUTPUT_COST_PER_MILLION_TOKENS", 0)
    cost_budget = _float("AI_COST_BUDGET_USD", 0.02)
    if (
        provider != "ollama"
        and cost_budget > 0
        and (input_rate <= 0 or output_rate <= 0)
    ):
        raise ConfigurationError(
            "Cloud providers require both AI_INPUT_COST_PER_MILLION_TOKENS and "
            "AI_OUTPUT_COST_PER_MILLION_TOKENS to enforce AI_COST_BUDGET_USD"
        )

    return Settings(
        ai_provider=provider,
        ai_model=model,
        ai_vision_model=vision_model,
        openai_api_key=openai_key,
        azure_openai_api_key=azure_key,
        azure_openai_endpoint=azure_endpoint,
        azure_openai_api_version=azure_api_version,
        ollama_base_url=os.getenv(
            "OLLAMA_BASE_URL", "http://localhost:11434"
        ).strip(),
        auth_mode=auth_mode,
        local_user_id=os.getenv("LOCAL_USER_ID", "local-user").strip(),
        state_backend=state_backend,
        cosmos_endpoint=cosmos_endpoint,
        cosmos_key=os.getenv("COSMOS_KEY", "").strip(),
        cosmos_database=os.getenv("COSMOS_DATABASE", "nutrition-agent").strip(),
        cosmos_checkpoints_container=os.getenv(
            "COSMOS_CHECKPOINTS_CONTAINER", "agent-checkpoints"
        ).strip(),
        cosmos_history_container=os.getenv(
            "COSMOS_HISTORY_CONTAINER", "conversation-history"
        ).strip(),
        history_ttl_seconds=_int("CHAT_HISTORY_TTL_SECONDS", 30 * 24 * 60 * 60),
        allowed_origins=os.getenv("ALLOWED_ORIGINS", "*").strip(),
        max_json_bytes=_int("MAX_JSON_BYTES", 16 * 1024),
        max_image_bytes=_int("MAX_IMAGE_BYTES", 4 * 1024 * 1024),
        agent_enabled=_bool("AGENT_ENABLED", True),
        web_search_enabled=web_search_enabled,
        allowed_tools=allowed_tools,
        search_max_results=_int("SEARCH_MAX_RESULTS", 4),
        search_result_chars=_int("SEARCH_RESULT_CHARS", 4000),
        max_agent_steps=_int("MAX_AGENT_STEPS", 6),
        max_agent_seconds=_int("MAX_AGENT_SECONDS", 60),
        max_agent_tokens=_int("MAX_AGENT_TOKENS", 3000),
        max_completion_tokens=_int("MAX_COMPLETION_TOKENS", 700),
        max_tool_calls=_int("MAX_TOOL_CALLS", 2),
        max_tool_timeout_seconds=_int("MAX_TOOL_TIMEOUT_SECONDS", 10),
        max_context_messages=_int("MAX_CONTEXT_MESSAGES", 20),
        ai_cost_budget_usd=cost_budget,
        input_cost_per_million_tokens=input_rate,
        output_cost_per_million_tokens=output_rate,
        applicationinsights_connection_string=os.getenv(
            "APPLICATIONINSIGHTS_CONNECTION_STRING", ""
        ).strip(),
        otel_console_exporter=_bool("OTEL_CONSOLE_EXPORTER", False),
    )
