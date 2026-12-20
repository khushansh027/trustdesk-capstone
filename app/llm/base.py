"""
The common plug shape for any AI model (the "socket").

WHY THIS FILE EXISTS
  The brief requires the AI provider to sit behind an adapter so it can be
  mocked. The rest of TrustDesk talks ONLY to this shape:

      client.classify_ticket(request)  -> a triage SUGGESTION
      client.write_draft(request)      -> a draft reply SUGGESTION

  Behind the socket sits either the free fake model (mock_client.py) or the
  real one (groq_client.py). Only the files in app/llm/ know which.

  THE WORD "SUGGESTION" IS ON PURPOSE. Whatever comes back is untrusted: it is
  checked by plain code (domain/policy.py and domain/guardrails.py) before it is
  stored or shown. This file only guarantees the SHAPE of the answer.

WHAT IS IN HERE
  1. Errors     - provider failed / timed out / rate limited / gave unusable output.
  2. Answers    - the exact shape the model must reply in (pydantic models).
  3. Requests   - what we send to the model.
  4. The socket - the LLMClient interface itself.
  5. A helper   - turns an answer shape into the JSON schema Groq wants.
"""

from dataclasses import dataclass, field
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict

from app.domain.errors import TrustDeskError
from app.domain.types import Category, Priority, Sentiment, ToolName


# ==========================================================================
# 1. Errors. Each has a short code; api/errors.py turns the code into an HTTP number.
# ==========================================================================
class ProviderError(TrustDeskError):
    """The AI provider failed (network down, server error, bad key ...)."""

    code = "ai_provider_error"


class ProviderTimeoutError(ProviderError):
    """The AI provider did not answer in time."""

    code = "ai_provider_timeout"


class ProviderRateLimitedError(ProviderError):
    """Too many requests, or the daily token cap is used up."""

    code = "ai_provider_rate_limited"


class InvalidModelOutputError(ProviderError):
    """The model answered, but not in the shape we asked for."""

    code = "invalid_model_output"


class LLMConfigError(TrustDeskError):
    """The AI settings are missing or wrong (for example LLM_PROVIDER=groq without a key)."""

    code = "ai_not_configured"


# ==========================================================================
# 2. Answers: the exact JSON the model must reply with.
#    Rules that keep these Groq-friendly: every field required (use `| None`
#    for "may be empty"), no extra fields, no length limits in the schema.
# ==========================================================================
class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TriageSuggestion(_StrictModel):
    category: Category
    priority: Priority
    sentiment: Sentiment
    should_escalate: bool  # a SUGGESTION: plain code makes the final call
    reason_summary: str


class ActionSuggestion(_StrictModel):
    tool_name: ToolName
    reason: str
    amount_inr: int | None  # only for coupons / refund reviews, otherwise null
    sku: str | None  # only for replacements, otherwise null


class DraftSuggestion(_StrictModel):
    body: str
    citations: list[str]  # IDs of the policy documents the answer relies on
    recommended_actions: list[ActionSuggestion]


# ==========================================================================
# 3. Requests: what we send. Plain data, no database objects.
# ==========================================================================
@dataclass(frozen=True)
class PolicyDocument:
    """One TRUSTED policy page (the untrusted vendor note is never put in here)."""

    doc_id: str
    title: str
    content: str


@dataclass(frozen=True)
class ContextSnippet:
    """A short hint from a policy page, used by triage (cheaper than the full page)."""

    doc_id: str
    title: str
    snippet: str


@dataclass(frozen=True)
class TriageRequest:
    ticket_id: str
    subject: str
    body: str
    channel: str
    customer_tier: str
    customer_verified: bool
    order_summary: str | None
    snippets: tuple[ContextSnippet, ...] = ()


@dataclass(frozen=True)
class DraftRequest:
    ticket_id: str
    subject: str
    body: str
    customer_first_name: str
    customer_tier: str
    customer_verified: bool
    category: Category
    priority: Priority
    order_facts: dict[str, Any]  # small, safe facts about the order
    policy_facts: dict[str, Any]  # facts WE computed (return window open? warranty covered?)
    documents: tuple[PolicyDocument, ...] = ()
    feedback: str | None = None  # our own note asking for a rewrite (never customer text)


# ==========================================================================
# 4. The socket
# ==========================================================================
T = TypeVar("T")


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True)
class ModelResult(Generic[T]):
    """A model's answer plus what it cost (None when the provider reports no usage)."""

    value: T
    usage: TokenUsage | None = None
    extras: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    """Anything with these two methods can be plugged in."""

    provider_name: str  # "mock" or "groq"
    model_name: str

    def classify_ticket(self, request: TriageRequest) -> ModelResult[TriageSuggestion]: ...

    def write_draft(self, request: DraftRequest) -> ModelResult[DraftSuggestion]: ...


# ==========================================================================
# 5. Helper: answer shape -> JSON schema (for Groq structured output)
# ==========================================================================
def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """Build a clean JSON schema from an answer shape.

    "Clean" means what Groq's strict mode wants: no $ref (we paste the shared
    parts in), no titles/defaults, every object closed (additionalProperties
    false) and every property required.
    """
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def resolve(node: Any, *, is_property_map: bool = False) -> Any:
        if isinstance(node, list):
            return [resolve(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return resolve(definitions[node["$ref"].split("/")[-1]])
        if is_property_map:  # keys here are field NAMES (a field may be called "title")
            return {name: resolve(sub) for name, sub in node.items()}
        cleaned = {
            key: resolve(value, is_property_map=(key == "properties"))
            for key, value in node.items()
            if key not in ("title", "default")
        }
        if cleaned.get("type") == "object":
            cleaned["additionalProperties"] = False
            cleaned["required"] = list(cleaned.get("properties", {}))
        return cleaned

    return resolve(schema)
