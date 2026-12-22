#!/usr/bin/env python
"""Curated free external LLM catalog, local settings, and OpenAI-compatible client."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / ".local-data" / "external_llm.json"
DEFAULT_TIMEOUT_SECONDS = 12.0
MIN_TIMEOUT_SECONDS = 5.0
MAX_TIMEOUT_SECONDS = 60.0
DEFAULT_PROVIDER = "opencode"
DEFAULT_MODEL = "deepseek-v4.1-flash-free"
DEFAULT_CHOICE = f"{DEFAULT_PROVIDER}|{DEFAULT_MODEL}"
ENV_PREFIX = "CHEM_EXTERNAL_LLM_"
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{1,119}$")

# Free tiers and model availability change over time. The admin can pick a
# listed model or enter any compatible model ID manually on /admin/llm.
FREE_PROVIDERS: list[dict[str, Any]] = [
    {
        "id": "opencode",
        "name": "OpenCode Console — DeepSeek V4.1 Flash 1214 Free",
        "base_url": "https://opencode.ai/inference/openai/v1",
        "signup_url": "https://opencode.ai/console",
        "docs_url": "https://opencode.ai/docs/zen/",
        "free_note": (
            "Бесплатная модель OpenCode Console (DeepSeek V4.1 Flash 1214 Free) "
            "через OpenAI-совместимый endpoint; нужен API-ключ OpenCode Console "
            "(переменная OPENCODE_API_KEY или ключ из консоли)."
        ),
        "models": [
            {
                "id": DEFAULT_MODEL,
                "label": "DeepSeek V4.1 Flash 1214 Free",
                "recommended": True,
                "default": True,
                "note": (
                    "Модель по умолчанию; в OpenCode выбирается как "
                    "opencode/deepseek-v4.1-flash-free."
                ),
            },
        ],
    },
    {
        "id": "openrouter",
        "name": "OpenRouter — бесплатные модели (:free)",
        "base_url": "https://openrouter.ai/api/v1",
        "signup_url": "https://openrouter.ai/keys",
        "docs_url": "https://openrouter.ai/docs",
        "free_note": (
            "Бесплатные модели с суффиксом :free; доступность и лимиты "
            "меняются, при необходимости укажите актуальный ID модели вручную."
        ),
        "models": [
            {
                "id": "deepseek/deepseek-chat-v3-0324:free",
                "label": "DeepSeek Chat v3 0324 (:free)",
                "recommended": True,
                "note": "Хорошо следует русским инструкциям и JSON-схеме.",
            },
            {
                "id": "meta-llama/llama-3.3-70b-instruct:free",
                "label": "Llama 3.3 70B Instruct (:free)",
                "recommended": True,
                "note": "Крупная модель для содержательных ответов.",
            },
            {
                "id": "deepseek/deepseek-r1:free",
                "label": "DeepSeek R1 (:free)",
                "note": "Модель рассуждений; может отвечать дольше.",
            },
            {
                "id": "qwen/qwen3-30b-a3b:free",
                "label": "Qwen3 30B A3B (:free)",
                "note": "Хорошо работает с русским текстом.",
            },
            {
                "id": "google/gemma-3-27b-it:free",
                "label": "Gemma 3 27B IT (:free)",
            },
            {
                "id": "mistralai/mistral-small-3.2-24b-instruct:free",
                "label": "Mistral Small 3.2 24B (:free)",
            },
        ],
    },
    {
        "id": "groq",
        "name": "Groq Cloud — бесплатный тариф",
        "base_url": "https://api.groq.com/openai/v1",
        "signup_url": "https://console.groq.com/keys",
        "docs_url": "https://console.groq.com/docs",
        "free_note": (
            "Бесплатный тариф с лимитами запросов/токенов; модели OpenAI-совместимы."
        ),
        "models": [
            {
                "id": "llama-3.3-70b-versatile",
                "label": "Llama 3.3 70B Versatile",
                "recommended": True,
                "note": "Быстрый ответ и хорошее качество на русском.",
            },
            {
                "id": "openai/gpt-oss-120b",
                "label": "GPT-OSS 120B",
                "recommended": True,
                "note": "Сильная открытая модель, быстрый вывод Groq.",
            },
            {
                "id": "openai/gpt-oss-20b",
                "label": "GPT-OSS 20B",
                "note": "Меньше и быстрее, чем 120B.",
            },
            {
                "id": "llama-3.1-8b-instant",
                "label": "Llama 3.1 8B Instant",
                "note": "Самая быстрая, но проще в рассуждениях.",
            },
            {
                "id": "qwen/qwen3-32b",
                "label": "Qwen3 32B",
            },
        ],
    },
    {
        "id": "gemini",
        "name": "Google Gemini API — бесплатный тариф",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "signup_url": "https://aistudio.google.com/apikey",
        "docs_url": "https://ai.google.dev/gemini-api/docs/openai",
        "free_note": (
            "Бесплатный тариф Gemini API (лимиты по запросам/токенам); "
            "используется OpenAI-совместимый endpoint."
        ),
        "models": [
            {
                "id": "gemini-2.5-flash",
                "label": "Gemini 2.5 Flash",
                "recommended": True,
                "note": "Быстрая и хорошо понимает русский язык.",
            },
            {
                "id": "gemini-2.5-flash-lite",
                "label": "Gemini 2.5 Flash-Lite",
                "note": "Ещё быстрее, с большими лимитами бесплатного тарифа.",
            },
            {
                "id": "gemini-2.0-flash",
                "label": "Gemini 2.0 Flash",
            },
        ],
    },
    {
        "id": "cerebras",
        "name": "Cerebras Inference — бесплатный тариф",
        "base_url": "https://api.cerebras.ai/v1",
        "signup_url": "https://cloud.cerebras.ai/",
        "docs_url": "https://inference-docs.cerebras.ai/",
        "free_note": (
            "Бесплатный тариф с лимитами; очень быстрый вывод открытых моделей."
        ),
        "models": [
            {
                "id": "llama-3.3-70b",
                "label": "Llama 3.3 70B",
                "recommended": True,
            },
            {
                "id": "qwen-3-32b",
                "label": "Qwen3 32B",
            },
            {
                "id": "gpt-oss-120b",
                "label": "GPT-OSS 120B",
            },
        ],
    },
    {
        "id": "mistral",
        "name": "Mistral AI — бесплатный тариф API",
        "base_url": "https://api.mistral.ai/v1",
        "signup_url": "https://console.mistral.ai/api-keys",
        "docs_url": "https://docs.mistral.ai/",
        "free_note": (
            "Бесплатный тариф (Experiment) с ограничениями по частоте запросов."
        ),
        "models": [
            {
                "id": "mistral-small-latest",
                "label": "Mistral Small (latest)",
                "recommended": True,
            },
            {
                "id": "open-mistral-nemo",
                "label": "Mistral NeMo",
            },
        ],
    },
]


class ExternalLLMError(RuntimeError):
    """Sanitized external LLM failure (never contains the API key)."""


def catalog() -> list[dict[str, Any]]:
    return FREE_PROVIDERS


def provider_by_id(provider_id: str) -> dict[str, Any] | None:
    for provider in FREE_PROVIDERS:
        if provider["id"] == provider_id:
            return provider
    return None


def find_model(provider_id: str, model_id: str) -> dict[str, Any] | None:
    provider = provider_by_id(provider_id)
    if provider is None:
        return None
    for model in provider["models"]:
        if model["id"] == model_id:
            return model
    return None


def valid_model_id(model_id: str) -> bool:
    return bool(MODEL_ID_RE.match(model_id or ""))


def parse_timeout(value: Any, default: float = DEFAULT_TIMEOUT_SECONDS) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        return default
    if timeout != timeout:  # NaN
        return default
    return max(MIN_TIMEOUT_SECONDS, min(MAX_TIMEOUT_SECONDS, timeout))


def mask_api_key(api_key: str) -> str:
    key = (api_key or "").strip()
    if not key:
        return ""
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:3]}…{key[-4:]}"


def _sanitize(text: str, api_key: str) -> str:
    if api_key and len(api_key) >= 4:
        text = text.replace(api_key, mask_api_key(api_key))
    return text


def _normalize_settings(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    return {
        "provider": str(data.get("provider") or "").strip(),
        "model": str(data.get("model") or "").strip(),
        "api_key": str(data.get("api_key") or "").strip(),
        "base_url": str(data.get("base_url") or "").strip(),
        "timeout_seconds": parse_timeout(
            data.get("timeout_seconds"), DEFAULT_TIMEOUT_SECONDS
        ),
    }


def load_settings(path: Path | str | None = None) -> dict[str, Any]:
    target = Path(path) if path else SETTINGS_PATH
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return _normalize_settings(raw)


def write_settings(path: Path | str | None, settings: dict[str, Any]) -> None:
    target = Path(path) if path else SETTINGS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _normalize_settings(settings)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temp.replace(target)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass


def resolve_config(path: Path | str | None = None) -> dict[str, Any]:
    """Merge saved file settings with CHEM_EXTERNAL_LLM_* environment overrides."""
    target = Path(path) if path else SETTINGS_PATH
    file_data = load_settings(target)
    provider = file_data.get("provider", "")
    model = file_data.get("model", "")
    api_key = file_data.get("api_key", "")
    file_base_url = file_data.get("base_url", "")
    base_url = file_base_url
    timeout = file_data.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)

    env_provider = os.environ.get(ENV_PREFIX + "PROVIDER", "").strip()
    env_model = os.environ.get(ENV_PREFIX + "MODEL", "").strip()
    env_key = os.environ.get(ENV_PREFIX + "API_KEY", "").strip()
    env_base = os.environ.get(ENV_PREFIX + "BASE_URL", "").strip()
    env_timeout = os.environ.get(ENV_PREFIX + "TIMEOUT_SECONDS", "").strip()
    if env_provider:
        provider = env_provider
    if env_model:
        model = env_model
    if env_key:
        api_key = env_key
    if env_base:
        base_url = env_base
    if env_timeout:
        timeout = parse_timeout(env_timeout, timeout)

    if not provider:
        provider = DEFAULT_PROVIDER
    if not model and provider == DEFAULT_PROVIDER:
        model = DEFAULT_MODEL

    env_source = any([env_provider, env_model, env_key, env_base, env_timeout])
    if not api_key and provider == "opencode":
        opencode_key = os.environ.get("OPENCODE_API_KEY", "").strip()
        if opencode_key:
            api_key = opencode_key
            env_source = True

    provider_entry = provider_by_id(provider)
    if not base_url and provider_entry is not None:
        base_url = provider_entry["base_url"]
    timeout = parse_timeout(timeout, DEFAULT_TIMEOUT_SECONDS)
    configured = bool(provider and model and api_key and base_url)
    listed_model = find_model(provider, model) if provider and model else None
    choice = f"{provider}|{model}" if listed_model is not None else ""
    if env_source:
        source = "env"
    elif file_data:
        source = "file"
    else:
        source = "none"
    return {
        "provider": provider,
        "provider_name": provider_entry["name"] if provider_entry else provider,
        "model": model,
        "api_key": api_key,
        "api_key_masked": mask_api_key(api_key),
        "base_url": base_url,
        "base_url_override": file_base_url,
        "timeout_seconds": timeout,
        "configured": configured,
        "source": source,
        "choice": choice,
        "custom_model": model if model and not choice else "",
        "is_default": provider == DEFAULT_PROVIDER and model == DEFAULT_MODEL,
    }


def public_config(config: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if key != "api_key"}


def build_client(
    config: dict[str, Any],
    *,
    transport: httpx.BaseTransport | None = None,
    timeout_seconds: float | None = None,
) -> "ExternalLLMClient":
    if not config.get("configured"):
        raise ExternalLLMError(
            "Внешняя LLM не настроена: укажите провайдера, модель и API-ключ."
        )
    return ExternalLLMClient(
        config,
        transport=transport,
        timeout_seconds=timeout_seconds,
    )


class ExternalLLMClient:
    """Small OpenAI-compatible chat client with a hard per-request deadline."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float | None = None,
    ):
        self.provider = str(config.get("provider") or "").strip()
        self.model = str(config.get("model") or "").strip()
        self.api_key = str(config.get("api_key") or "").strip()
        self.base_url = str(config.get("base_url") or "").strip().rstrip("/")
        if not (self.provider and self.model and self.api_key and self.base_url):
            raise ExternalLLMError(
                "Внешняя LLM не настроена: укажите провайдера, модель и API-ключ."
            )
        if not valid_model_id(self.model):
            raise ExternalLLMError("Некорректный идентификатор модели.")
        self.timeout_seconds = parse_timeout(
            timeout_seconds
            if timeout_seconds is not None
            else config.get("timeout_seconds")
        )
        self.backend_name = f"external:{self.provider}/{self.model}"
        self._transport = transport
        self._deadline = time.monotonic() + self.timeout_seconds

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return self.base_url + "/chat/completions"

    def _remaining(self) -> float:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0.5:
            raise ExternalLLMError("Внешняя LLM не ответила в отведённое время.")
        return remaining

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Title": "Chemistry RAG Tutor",
        }

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        remaining = self._remaining()
        timeout = httpx.Timeout(
            connect=min(5.0, remaining),
            read=remaining,
            write=min(10.0, remaining),
            pool=min(5.0, remaining),
        )
        try:
            with httpx.Client(transport=self._transport, timeout=timeout) as client:
                return client.post(
                    self._endpoint(), headers=self._headers(), json=payload
                )
        except httpx.TimeoutException as exc:
            raise ExternalLLMError(
                "Внешняя LLM не ответила в отведённое время."
            ) from exc
        except httpx.HTTPError as exc:
            raise ExternalLLMError(
                "Ошибка сети при обращении к внешней LLM."
            ) from exc

    @staticmethod
    def _error_detail(response: httpx.Response, api_key: str) -> str:
        detail = ""
        try:
            data = response.json()
        except ValueError:
            data = None
        if isinstance(data, dict):
            error = data.get("error")
            if isinstance(error, dict):
                detail = str(error.get("message") or error.get("code") or "")
            elif error:
                detail = str(error)
            elif data.get("message"):
                detail = str(data["message"])
        if not detail:
            detail = response.text or ""
        detail = _sanitize(detail, api_key).strip().replace("\n", " ")
        return detail[:300]

    def create_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        temperature: float = 0.1,
        max_tokens: int = 768,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not messages:
            raise ExternalLLMError("Пустой запрос к внешней LLM.")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            if response_format.get("type") == "json_schema":
                payload["response_format"] = {"type": "json_object"}
            else:
                payload["response_format"] = response_format
        response = self._post(payload)
        if response.status_code in (400, 422) and "response_format" in payload:
            # Some free OpenAI-compatible providers reject response_format even
            # though the prompt already asks for a single JSON object.
            payload.pop("response_format", None)
            response = self._post(payload)
        if response.status_code >= 400:
            detail = self._error_detail(response, self.api_key)
            raise ExternalLLMError(
                f"Внешняя LLM вернула HTTP {response.status_code}"
                + (f": {detail}" if detail else ".")
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise ExternalLLMError(
                "Внешняя LLM вернула некорректный JSON."
            ) from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ExternalLLMError(
                "Внешняя LLM вернула ответ неожиданного формата."
            ) from exc
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            )
        content = str(content or "")
        if not content.strip():
            raise ExternalLLMError("Внешняя LLM вернула пустой ответ.")
        return {
            "choices": [{"message": {"content": content}}],
            "model": self.model,
            "backend": self.backend_name,
        }

    def check_connection(self) -> str:
        result = self.create_chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": "Ответь одним коротким словом: ок",
                }
            ],
            temperature=0.0,
            max_tokens=8,
            response_format=None,
        )
        content = result["choices"][0]["message"]["content"].strip()
        return content[:200] or "ок"
