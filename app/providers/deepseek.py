"""OpenAI-compatible DeepSeek and GLM chat completions."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import httpx
from pydantic import SecretStr

from app.config.settings import Settings
from app.core.exceptions import LLMProviderError
from app.core.retry import is_retryable_status, with_exponential_backoff
from app.providers.base import LLMResponse
from app.schemas.common import TokenUsage

logger = logging.getLogger(__name__)


class _ChatProvider:
    """OpenAI-compatible chat completions client.

    Timeouts are split so a hung connect does not block a worker forever.
    400/401/403 are not retried.
    """

    _key: SecretStr
    _model: str
    _base_url: str
    _name: str

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._base_url.rstrip("/"),
            timeout=httpx.Timeout(
                connect=3.0,
                read=settings.llm_timeout_seconds,
                write=10.0,
                pool=5.0,
            ),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def ping(self) -> bool:
        """Do not call chat completions here — readiness must stay cheap."""
        return bool(self._key.get_secret_value())

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
    ) -> LLMResponse:
        api_key = self._key.get_secret_value()
        if not api_key:
            raise LLMProviderError(f"{self._name} API key is not configured")

        payload: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self._name == "GLM":
            payload["thinking"] = {"type": "disabled"}
        if response_format is not None:
            payload["response_format"] = response_format

        async def _call() -> LLMResponse:
            try:
                response = await self._client.post(
                    "/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
            except httpx.TimeoutException as exc:
                raise LLMProviderError(f"{self._name} request timed out", timeout=True) from exc
            except httpx.HTTPError as exc:
                raise LLMProviderError(f"{self._name} transport error") from exc

            if response.status_code in {400, 401, 403, 404, 422}:
                raise LLMProviderError(
                    f"{self._name} HTTP {response.status_code}",
                    retryable=False,
                )
            if response.status_code == 429:
                raise LLMProviderError(f"{self._name} rate limited", rate_limited=True)
            if is_retryable_status(response.status_code):
                raise LLMProviderError(f"{self._name} HTTP {response.status_code}")
            if response.status_code >= 400:
                raise LLMProviderError(f"{self._name} HTTP {response.status_code}")

            body = response.json()
            try:
                content = body["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMProviderError(f"{self._name} response missing choices") from exc
            usage_raw = body.get("usage") or {}
            usage = TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                completion_tokens=int(usage_raw.get("completion_tokens") or 0),
                total_tokens=int(usage_raw.get("total_tokens") or 0),
            )
            return LLMResponse(content=content or "", usage=usage, model=self._model)

        return await with_exponential_backoff(
            _call,
            max_attempts=self._settings.llm_max_retries,
            operation_name=f"{self._name.lower()}.generate",
        )

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
    ) -> AsyncIterator[str]:
        api_key = self._key.get_secret_value()
        if not api_key:
            raise LLMProviderError(f"{self._name} API key is not configured")

        payload: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if self._name == "GLM":
            payload["thinking"] = {"type": "disabled"}
        if response_format is not None:
            payload["response_format"] = response_format

        try:
            async with self._client.stream(
                "POST",
                "/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            ) as response:
                if response.status_code in {400, 401, 403, 404, 422}:
                    raise LLMProviderError(
                        f"{self._name} HTTP {response.status_code}",
                        retryable=False,
                    )
                if response.status_code == 429:
                    raise LLMProviderError(f"{self._name} rate limited", rate_limited=True)
                if is_retryable_status(response.status_code):
                    raise LLMProviderError(f"{self._name} HTTP {response.status_code}")
                if response.status_code >= 400:
                    raise LLMProviderError(f"{self._name} HTTP {response.status_code}")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0].get("delta", {}).get("content") or ""
                    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                        continue
                    if delta:
                        yield delta
        except httpx.TimeoutException as exc:
            raise LLMProviderError(f"{self._name} stream timed out", timeout=True) from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"{self._name} stream transport error") from exc


class DeepSeekProvider(_ChatProvider):
    _name = "DeepSeek"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._base_url = settings.deepseek_base_url
        self._model = settings.deepseek_model
        self._key = settings.deepseek_api_key
        super().__init__(settings, client)


class GLMProvider(_ChatProvider):
    _name = "GLM"
    _base_url = "https://open.bigmodel.cn/api/paas/v4"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._model = settings.glm_model
        self._key = settings.glm_api_key
        super().__init__(settings, client)
