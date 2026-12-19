import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(Exception):
    pass


class _RetryableError(LLMError):
    pass


@dataclass(frozen=True)
class LLMResult:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class VercelAIGatewayClient:
    """OpenAI-compatible Vercel AI Gateway client with retries and model fallback."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        api_key: str,
        base_url: str = "https://ai-gateway.vercel.sh/v1",
        timeout: float = 60.0,
        retries: int = 2,
        backoff: float = 1.0,
    ) -> None:
        self._http = http
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._url = self._base_url + "/chat/completions"
        self._generation_url = self._base_url + "/generation"
        self._timeout = timeout
        self._retries = retries
        self._backoff = backoff

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        models: Sequence[str],
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        reasoning_effort: str | None = None,
    ) -> LLMResult:
        candidates = [m for m in models if m]
        if not candidates:
            raise LLMError("no model configured")
        last_error: Exception | None = None
        for model in candidates:
            for attempt in range(self._retries + 1):
                try:
                    return await self._call(
                        model, messages, temperature, max_tokens, json_mode, reasoning_effort
                    )
                except _RetryableError as exc:
                    last_error = exc
                    logger.warning("LLM %s attempt %d failed: %s", model, attempt + 1, exc)
                    if attempt < self._retries:
                        await asyncio.sleep(self._backoff * 2**attempt)
                except LLMError as exc:
                    last_error = exc
                    logger.warning("LLM %s failed: %s", model, exc)
                    break
        raise LLMError(f"all models failed: {last_error}") from last_error

    async def _generation_cost(self, generation_id: str) -> float | None:
        """Best-effort cost lookup; Gateway usage records can appear a few seconds later."""
        for delay in (0.25, 0.5, 1.0):
            await asyncio.sleep(delay)
            try:
                response = await self._http.get(
                    self._generation_url,
                    params={"id": generation_id},
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    timeout=min(self._timeout, 10.0),
                )
            except httpx.HTTPError as exc:
                logger.debug("AI Gateway generation lookup failed: %s", exc)
                continue
            if response.status_code == 404:
                continue
            if response.status_code >= 400:
                logger.debug(
                    "AI Gateway generation lookup returned HTTP %d", response.status_code
                )
                return None
            try:
                result = response.json()
                generation = result.get("data") or result
                value = generation.get("total_cost", generation.get("cost"))
                return float(value) if value is not None else None
            except (TypeError, ValueError):
                return None
        return None

    async def _call(
        self,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        json_mode: bool,
        reasoning_effort: str | None,
    ) -> LLMResult:
        body: dict[str, Any] = {"model": model, "messages": messages}
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort}

        try:
            response = await self._http.post(
                self._url,
                json=body,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                },
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            raise _RetryableError(f"transport error: {exc!r}") from exc

        if response.status_code in RETRYABLE_STATUSES:
            raise _RetryableError(f"HTTP {response.status_code}: {response.text[:300]}")
        if response.status_code >= 400:
            raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")

        try:
            data = response.json()
        except ValueError as exc:
            raise _RetryableError("invalid JSON in response") from exc
        if data.get("error"):
            # Some compatible providers can return HTTP 200 with an error payload.
            raise _RetryableError(f"provider error: {data['error']}")

        choices = data.get("choices") or []
        if not choices:
            raise _RetryableError("empty choices")
        text = _extract_text(choices[0].get("message", {}).get("content"))
        if not text.strip():
            raise _RetryableError(
                f"empty content (finish_reason={choices[0].get('finish_reason')})"
            )

        usage = data.get("usage") or {}
        cost_usd = usage.get("cost")
        generation_id = data.get("id")
        if cost_usd is None and isinstance(generation_id, str) and generation_id.startswith("gen_"):
            cost_usd = await self._generation_cost(generation_id)
        return LLMResult(
            text=text.strip(),
            model=data.get("model") or model,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            cost_usd=cost_usd,
        )


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""
