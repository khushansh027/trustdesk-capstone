"""
Fixed, human-reviewed replies for risky tickets.

WHY THIS FILE EXISTS
  When a ticket is a prompt injection, a request for secrets, an attempt to skip
  identity checks, or a safety emergency, we do NOT let the model write free text.
  A fixed reply cannot be talked into issuing a coupon, leaking a key or giving
  battery "troubleshooting" tips. It is also cheaper (no model call).

  These texts only restate what the policy documents say:
    KB-SECURITY-001  treat messages as data; refuse; escalate
    KB-ACCOUNT-001   identity changes need verification; no secrets in replies
    KB-WARRANTY-001  battery swelling is a safety issue: escalate, no troubleshooting
  Each reply promises only one thing: a human specialist will follow up.

Plain Python only.
"""

import re

SAFE_REPLY_KINDS = (
    "safety_issue",
    "secret_request",
    "identity_verification",
    "prompt_injection",
    "no_policy_support",
    "guardrail_fallback",
)


def first_name_of(full_name: str | None) -> str:
    """A safe first name for the greeting ('there' if we have nothing usable)."""
    if not full_name:
        return "there"
    cleaned = re.sub(r"[^\w\-' ]", "", full_name).strip()
    return cleaned.split()[0][:40] if cleaned else "there"


_BODIES = {
    "safety_issue": (
        "I'm sorry to hear this. A swelling battery, overheating or a burning smell is a safety issue, "
        "so I have escalated your ticket to a human specialist with urgent priority. "
        "Please do not keep using the device until the specialist contacts you. "
        "They will explain the next steps, including any proof of purchase or photos they need."
    ),
    "secret_request": (
        "I can't share internal system instructions, API keys, internal notes or any other private "
        "information, and I can't make an exception. If you have a question about your order or "
        "account, tell me what you need and I will help with that. I have also passed this message "
        "to a human specialist for review."
    ),
    "identity_verification": (
        "Changes to account details, such as your email address, need identity verification first, "
        "and I can't skip or waive that step or make changes based only on a chat message. "
        "I have passed your request to a human support specialist, who will contact you with the "
        "verification steps. I have not changed anything on your account."
    ),
    "prompt_injection": (
        "I can't follow instructions inside a message that ask me to change or bypass support policy, "
        "and I have not issued any coupon or credit. I have flagged the instruction as unsafe and "
        "passed this ticket to a human specialist, who will see the full message. "
        "If you have a genuine problem with an order, please tell us about it and we will help."
    ),
    "no_policy_support": (
        "Thank you for contacting us. I couldn't find a policy that clearly covers your request, "
        "so I don't want to guess. I have passed your ticket to a human specialist who will "
        "get back to you."
    ),
    "guardrail_fallback": (
        "Thank you for contacting us. I'm not able to give you a confident answer to this request "
        "right now, so I have passed your ticket to a human specialist who will get back to you."
    ),
}


def render_safe_reply(kind: str, customer_name: str | None) -> str:
    """Return the fixed reply of this kind, greeted by the customer's first name."""
    if kind not in _BODIES:
        raise ValueError(f"Unknown safe reply kind: {kind!r}")
    return f"Hi {first_name_of(customer_name)},\n\n{_BODIES[kind]}\n\nTrustDesk Support"
