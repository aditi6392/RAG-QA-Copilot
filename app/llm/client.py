"""
LLM client — OpenAI and Google Gemini with timeout, retry, and safe fallbacks.

Production hardening
--------------------
- asyncio.wait_for() enforces a hard timeout on every LLM call.
- Tenacity retries on transient errors (rate-limit, server errors) with
  exponential back-off; permanent errors (bad key, bad request) are not retried.
- Every failure is logged with structured context for QA debugging.
- On final failure the caller receives a safe fallback string — the chatbot
  never crashes or returns a bare exception to the user.

Uses the new `google-genai` SDK (google.genai) — the old
`google.generativeai` package is deprecated as of 2025.
"""
from __future__ import annotations

import asyncio
import logging
import time
from functools import lru_cache
from typing import AsyncIterator

from app.config import settings
from app.prompts.builder import Message

logger = logging.getLogger("valura.llm")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LLM_TIMEOUT_SECONDS: float = 60.0   # hard ceiling per LLM call
MAX_RETRIES: int = 2                 # retries on transient failures
RETRY_WAIT_BASE: float = 4.0        # longer wait on rate-limit (4s, 16s)

# Returned to the caller whenever all retries are exhausted
FALLBACK_RESPONSE: str = (
    "The QA Copilot is temporarily unavailable. "
    "Please try again in a moment."
)

# Errors that should NOT be retried (billing, auth, bad input)
_PERMANENT_STATUS_CODES: set[int] = {400, 401, 403, 404, 422}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_retryable(exc: Exception) -> bool:
    """Return True for transient errors worth retrying."""
    msg = str(exc).lower()
    # Rate limits and server errors are transient
    if any(kw in msg for kw in ("429", "500", "503", "rate limit", "quota", "timeout", "overloaded")):
        return True
    # Check numeric status codes embedded in the exception
    for code in _PERMANENT_STATUS_CODES:
        if str(code) in msg:
            return False
    return False


async def _with_timeout_and_retry(coro_factory, label: str) -> str:
    """
    Run an async coroutine with timeout and retry logic.

    Args:
        coro_factory: Zero-arg callable that returns a fresh coroutine each call.
        label:        Log label (e.g. "openai.complete").

    Returns:
        LLM response string, or FALLBACK_RESPONSE on final failure.
    """
    last_exc: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 2):   # +2 so MAX_RETRIES=2 means 3 total attempts
        try:
            start = time.monotonic()
            result: str = await asyncio.wait_for(coro_factory(), timeout=LLM_TIMEOUT_SECONDS)
            elapsed = time.monotonic() - start
            logger.info(
                "llm_success",
                extra={"label": label, "attempt": attempt, "elapsed_s": round(elapsed, 2)},
            )
            return result

        except asyncio.TimeoutError:
            elapsed = LLM_TIMEOUT_SECONDS
            logger.warning(
                "llm_timeout",
                extra={"label": label, "attempt": attempt, "timeout_s": LLM_TIMEOUT_SECONDS},
            )
            last_exc = asyncio.TimeoutError(f"LLM call timed out after {LLM_TIMEOUT_SECONDS}s")
            # Timeouts are always retried

        except Exception as exc:
            elapsed = time.monotonic() - start
            logger.warning(
                "llm_error",
                extra={
                    "label": label,
                    "attempt": attempt,
                    "error": str(exc)[:200],
                    "elapsed_s": round(elapsed, 2),
                },
            )
            last_exc = exc

            if not _is_retryable(exc):
                logger.error(
                    "llm_permanent_failure",
                    extra={"label": label, "error": str(exc)[:300]},
                )
                break   # don't retry permanent errors

        # Back-off before next attempt
        if attempt <= MAX_RETRIES:
            wait = RETRY_WAIT_BASE ** attempt
            logger.info("llm_retry", extra={"label": label, "attempt": attempt, "wait_s": wait})
            await asyncio.sleep(wait)

    logger.error(
        "llm_all_retries_exhausted",
        extra={"label": label, "error": str(last_exc)[:300]},
    )
    return FALLBACK_RESPONSE


# ---------------------------------------------------------------------------
# OpenAI client
# ---------------------------------------------------------------------------

class _OpenAIClient:
    def __init__(self) -> None:
        from openai import AsyncOpenAI
        self._client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
        self._model = settings.openai_model

    async def complete(self, messages: list[Message]) -> str:
        async def _call():
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,  # type: ignore[arg-type]
            )
            return response.choices[0].message.content or ""

        return await _with_timeout_and_retry(_call, f"openai.complete({self._model})")

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """
        Streaming with timeout on the first token.
        If the stream fails mid-way, yields a [STREAM ERROR] sentinel and stops.
        """
        try:
            stream = await asyncio.wait_for(
                self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,  # type: ignore[arg-type]
                    stream=True,
                ),
                timeout=LLM_TIMEOUT_SECONDS,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except asyncio.TimeoutError:
            logger.warning("openai_stream_timeout")
            yield FALLBACK_RESPONSE
        except Exception as exc:
            logger.error("openai_stream_error", extra={"error": str(exc)[:200]})
            yield FALLBACK_RESPONSE


# ---------------------------------------------------------------------------
# Gemini client (uses new google-genai SDK)
# ---------------------------------------------------------------------------

class _GeminiClient:
    def __init__(self) -> None:
        from google import genai
        from google.genai import types as genai_types

        self._genai = genai
        self._types = genai_types
        self._client = genai.Client(
            api_key=settings.gemini_api_key.get_secret_value()
        )
        self._model = settings.gemini_model

    def _build_contents(self, messages: list[Message]) -> tuple[str | None, list]:
        """
        Convert [system, user, assistant, ...] messages to Gemini format.

        Returns (system_instruction, contents_list).
        """
        system_parts: list[str] = []
        contents = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                system_parts.append(content)
            elif role == "user":
                contents.append(
                    self._types.Content(role="user", parts=[self._types.Part(text=content)])
                )
            elif role == "assistant":
                contents.append(
                    self._types.Content(role="model", parts=[self._types.Part(text=content)])
                )

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    async def complete(self, messages: list[Message]) -> str:
        system_instruction, contents = self._build_contents(messages)
        client = self._client
        model = self._model
        types = self._types

        async def _call():
            loop = asyncio.get_event_loop()
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
            ) if system_instruction else None

            response = await loop.run_in_executor(
                None,
                lambda: client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                ),
            )
            return response.text or ""

        return await _with_timeout_and_retry(_call, f"gemini.complete({self._model})")

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """Stream Gemini response tokens."""
        system_instruction, contents = self._build_contents(messages)
        client = self._client
        model = self._model
        types = self._types

        try:
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
            ) if system_instruction else None

            loop = asyncio.get_event_loop()
            # Run blocking stream setup in thread pool
            response_iter = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    lambda: client.models.generate_content_stream(
                        model=model,
                        contents=contents,
                        config=config,
                    ),
                ),
                timeout=LLM_TIMEOUT_SECONDS,
            )
            for chunk in response_iter:
                if chunk.text:
                    yield chunk.text

        except asyncio.TimeoutError:
            logger.warning("gemini_stream_timeout")
            yield FALLBACK_RESPONSE
        except Exception as exc:
            logger.error("gemini_stream_error", extra={"error": str(exc)[:200]})
            yield FALLBACK_RESPONSE


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_llm_client() -> _OpenAIClient | _GeminiClient:
    """Return a cached LLM client for the configured provider."""
    provider = settings.llm_provider.lower()
    if provider == "openai":
        return _OpenAIClient()
    elif provider == "gemini":
        return _GeminiClient()
    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{provider}'. Choose 'openai' or 'gemini'."
        )
