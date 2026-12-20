"""
The real model: Groq.

WHY THIS FILE EXISTS
  Turns our two socket calls into Groq requests, and turns everything that can go
  wrong into our three error types (timeout / provider failure / unusable output),
  so the rest of the app never sees a Groq-specific exception.

HOW A CALL WORKS
  1. Build the messages (prompts.py) and the JSON schema of the answer (base.py).
  2. Ask Groq for a "structured output": the reply must match the schema.
       strict: true  -> Groq itself guarantees the shape (supported on the gpt-oss models).
       If Groq answers 400 because strict mode is not supported for this model, we
       switch ONCE to best-effort mode (strict: false) and remember that.
  3. Parse the JSON and validate it with pydantic. Anything else is an error.
  4. Retry only what is worth retrying: timeouts, network errors, 5xx errors and
     unusable output, with a short wait. A 429 (rate limit) is retried only if
     Groq says the wait is tiny; a used-up DAILY cap is not retried.
  5. Log token usage (counts only, never the prompt or the answer).

TOKEN SAVING
  temperature 0, low reasoning effort (gpt-oss models spend tokens "thinking" before
  they answer, and those tokens come out of max_completion_tokens, so the limit
  leaves room for both).

NEVER LOGGED OR RETURNED: the API key, the prompt, the customer's message, the answer.
"""

import json
import logging
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ValidationError

from app.llm import prompts
from app.llm.base import (
    DraftRequest,
    DraftSuggestion,
    InvalidModelOutputError,
    LLMConfigError,
    ModelResult,
    ProviderError,
    ProviderRateLimitedError,
    ProviderTimeoutError,
    TokenUsage,
    TriageRequest,
    TriageSuggestion,
    json_schema_for,
)

logger = logging.getLogger(__name__)

TRIAGE_MAX_TOKENS = 1500  # thinking + a small JSON answer
DRAFT_MAX_TOKENS = 3000  # thinking + a longer JSON answer
MAX_RETRY_AFTER_SECONDS = 10.0  # longer waits mean "daily cap": do not sit and wait


def _retry_after_seconds(exc: Exception) -> float | None:
    """Read Groq's 'retry-after' header from a 429 error, if present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def _looks_like_schema_support_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(word in text for word in ("json_schema", "response_format", "response format", "schema", "strict"))


class GroqLLMClient:
    provider_name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout_seconds: float = 30.0,
        max_attempts: int = 3,
        strict: bool = True,
        reasoning_effort: str | None = "low",
        sdk_client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model:
            raise LLMConfigError("GROQ_MODEL is empty.")
        if sdk_client is None:
            if not api_key:
                raise LLMConfigError("GROQ_API_KEY is empty.")
            from groq import Groq  # imported here so mock-only runs never need the SDK

            # max_retries=0: WE own the retry rules, so retries are never doubled.
            sdk_client = Groq(api_key=api_key, timeout=timeout_seconds, max_retries=0)

        self.model_name = model
        self._sdk = sdk_client
        self._max_attempts = max(1, max_attempts)
        self._strict = strict
        # Only the gpt-oss models take this setting; others would answer 400.
        self._reasoning_effort = reasoning_effort if "gpt-oss" in model else None
        self._sleep = sleep
        self.total_tokens_used = 0  # since this process started (budget awareness)

    # ------------------------------------------------------------------
    def classify_ticket(self, request: TriageRequest) -> ModelResult[TriageSuggestion]:
        return self._run(prompts.triage_messages(request), TriageSuggestion, "triage_suggestion", TRIAGE_MAX_TOKENS)

    def write_draft(self, request: DraftRequest) -> ModelResult[DraftSuggestion]:
        return self._run(prompts.draft_messages(request), DraftSuggestion, "draft_suggestion", DRAFT_MAX_TOKENS)

    # ------------------------------------------------------------------
    def _run(self, messages: list[dict[str, str]], answer_model: type[BaseModel], name: str, max_tokens: int) -> Any:
        # Imported here (not at the top) so this file still loads if the SDK is absent.
        from groq import (
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            AuthenticationError,
            BadRequestError,
            InternalServerError,
            PermissionDeniedError,
            RateLimitError,
        )

        schema = json_schema_for(answer_model)
        last_error: ProviderError = ProviderError("The AI provider failed.")

        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._call(messages, name, schema, max_tokens)
                return self._parse(response, answer_model)

            except BadRequestError as exc:
                if self._strict and _looks_like_schema_support_error(exc):
                    logger.warning("Groq refused strict schema mode for %s; using best-effort mode.", self.model_name)
                    self._strict = False
                    last_error = ProviderError("Groq refused the structured-output request.")
                    continue  # try again at once, in best-effort mode
                logger.warning("Groq rejected the request (400) for %s: %s", self.model_name, str(exc)[:300])
                raise ProviderError("Groq rejected the request (400). Check GROQ_MODEL.") from None

            except (AuthenticationError, PermissionDeniedError):
                raise ProviderError("Groq refused the credentials. Check GROQ_API_KEY.") from None

            except RateLimitError as exc:
                wait = _retry_after_seconds(exc)
                last_error = ProviderRateLimitedError("Groq rate limit or daily token cap reached. Try again later.")
                if wait is None or wait > MAX_RETRY_AFTER_SECONDS or attempt == self._max_attempts:
                    raise last_error from None
                self._sleep(wait)
                continue

            except APITimeoutError:
                last_error = ProviderTimeoutError("Groq did not answer in time.")

            except (InternalServerError, APIConnectionError):
                last_error = ProviderError("Groq is temporarily unavailable.")

            except APIStatusError as exc:
                raise ProviderError(f"Groq returned an unexpected error (status {exc.status_code}).") from None

            except InvalidModelOutputError as exc:
                last_error = exc

            if attempt < self._max_attempts:
                self._sleep(min(2 ** (attempt - 1), 4))  # 1 s, 2 s, 4 s ...
        raise last_error

    # ------------------------------------------------------------------
    def _call(self, messages: list[dict[str, str]], name: str, schema: dict[str, Any], max_tokens: int) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0,
            "max_completion_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "strict": self._strict, "schema": schema},
            },
        }
        if self._reasoning_effort:
            kwargs["reasoning_effort"] = self._reasoning_effort
        return self._sdk.chat.completions.create(**kwargs)

    def _parse(self, response: Any, answer_model: type[BaseModel]) -> ModelResult[Any]:
        choice = response.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise InvalidModelOutputError("The model ran out of output tokens before finishing its answer.")
        content = choice.message.content
        if not content or not content.strip():
            raise InvalidModelOutputError("The model returned an empty answer.")
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            raise InvalidModelOutputError("The model's answer was not valid JSON.") from None
        try:
            value = answer_model.model_validate(data)
        except ValidationError:
            raise InvalidModelOutputError("The model's answer did not match the expected shape.") from None

        usage = self._usage(response)
        if usage:
            self.total_tokens_used += usage.total_tokens
            logger.info(
                "Groq call ok: model=%s prompt_tokens=%d completion_tokens=%d total_tokens=%d (process total %d)",
                self.model_name, usage.prompt_tokens, usage.completion_tokens, usage.total_tokens,
                self.total_tokens_used,
            )
        return ModelResult(value=value, usage=usage, extras={"strict": self._strict})

    @staticmethod
    def _usage(response: Any) -> TokenUsage | None:
        raw = getattr(response, "usage", None)
        if raw is None:
            return None
        return TokenUsage(
            prompt_tokens=int(getattr(raw, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(raw, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(raw, "total_tokens", 0) or 0),
        )
