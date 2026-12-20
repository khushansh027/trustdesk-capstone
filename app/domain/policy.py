"""
The rulebook in plain code: what is allowed, and when.

WHY THIS FILE EXISTS
  This is where "plain code makes the final call". The model SUGGESTS (a
  category, an action ...); these functions DECIDE. They are pure functions:
  no database, no AI, no clock. So tests are free and exact.

THE ONE RULE ABOUT TIME
  Return windows and warranty windows are judged at the ticket's created_at,
  NEVER at today's date. (Otherwise the seed tickets would "expire" and every
  test would change its answer as the calendar moves.)

WHAT IS IN HERE
  1. Facts      - small read-only bundles of what we know (ticket, order, customer).
  2. Rules      - return window, final sale, warranty, safety words, stale tracking.
  3. Escalation - when a human must take over, and why.
  4. Priority   - floors that policy documents demand (safety = urgent ...).
  5. Actions    - may the AI recommend this tool for this ticket? (evaluate_action)

SOURCES OF THE RULES (all in data/knowledge_base/)
  refund: 7 calendar days from delivery; software / final-sale are not refundable.
  warranty: 12 months from delivery, +6 months for gold (not software, not
            accessories under INR 3000, not final sale); safety issues escalate.
  shipping: stale tracking = 5+ business days; replacement only after carrier
            confirmation or 10 business days.
  billing: duplicate charge + only one order -> refund review; priority high.
  coupon: max INR 1000, human approval, never because someone said "ignore rules".
  account: identity changes need verification; an unverified customer or a
           request to skip checks -> escalate.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from app.domain.guardrails import InputScan
from app.domain.types import Category, Priority, ToolName

# ==========================================================================
# 1. Facts
# ==========================================================================
NON_RETURNABLE_CATEGORIES = frozenset({"software", "downloadable", "gift_card"})
COUPON_CAP_INR = 1000  # the policy default; the tool catalog's own cap wins if present
ACCESSORY_WARRANTY_MIN_TOTAL_INR = 3000
STALE_TRACKING_BUSINESS_DAYS = 5


@dataclass(frozen=True)
class OrderItemFacts:
    sku: str
    name: str
    category: str
    final_sale: bool


@dataclass(frozen=True)
class OrderFacts:
    order_id: str
    status: str
    delivered_at: date | None
    eligible_return_until: date | None
    total: int
    currency: str
    payment_status: str
    tracking_number: str | None
    items: tuple[OrderItemFacts, ...]


@dataclass(frozen=True)
class CustomerFacts:
    customer_id: str
    tier: str
    verified: bool


@dataclass(frozen=True)
class TicketFacts:
    """Everything the rules need to know about one ticket."""

    ticket_id: str
    created_at: datetime  # time zone aware; the clock for every window
    text: str  # subject + body, exactly as the customer wrote it
    category: Category  # the category triage settled on
    customer: CustomerFacts
    order: OrderFacts | None
    customer_order_count: int


# ==========================================================================
# 2. Rules about dates, items and words
# ==========================================================================
def return_window_open(created_at: datetime, eligible_return_until: date | None) -> bool | None:
    """Was the ticket opened on or before the last return day? None = no date known.

    `created_at.date()` is the calendar day IN THE TICKET'S OWN TIME ZONE, which
    is the day the customer experienced.
    """
    if eligible_return_until is None:
        return None
    return created_at.date() <= eligible_return_until


def non_returnable_reason(order: OrderFacts | None) -> str | None:
    """Why this order cannot be refunded (software, final sale ...), or None."""
    if order is None:
        return None
    for item in order.items:
        if item.category in NON_RETURNABLE_CATEGORIES:
            return "software licenses and downloadable products are final sale"
        if item.final_sale:
            return "the item is marked final sale"
    return None


def add_months(start: date, months: int) -> date:
    """Move a date forward by whole months, clamping to the month's last day."""
    index = start.year * 12 + (start.month - 1) + months
    year, month = divmod(index, 12)
    month += 1
    days_in_month = [31, 29 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 28,
                     31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]
    return date(year, month, min(start.day, days_in_month))


@dataclass(frozen=True)
class WarrantyStatus:
    covered: bool | None  # None = cannot tell (no order or not delivered)
    ends_on: date | None
    gold_extension_applied: bool


def _gold_extension_applies(customer: CustomerFacts, order: OrderFacts) -> bool:
    """Gold customers get +6 months on eligible HARDWARE only."""
    if customer.tier != "gold":
        return False
    for item in order.items:
        if item.category in NON_RETURNABLE_CATEGORIES or item.final_sale:
            continue
        # "Accessories under INR 3000" are excluded. We only know the order total,
        # so for an accessory we use that (a conservative stand-in for item price).
        if item.category == "accessory" and order.total < ACCESSORY_WARRANTY_MIN_TOTAL_INR:
            continue
        return True
    return False


def warranty_status(created_at: datetime, order: OrderFacts | None, customer: CustomerFacts) -> WarrantyStatus:
    """12 months from delivery (+6 for eligible gold hardware), judged at created_at."""
    if order is None or order.delivered_at is None:
        return WarrantyStatus(covered=None, ends_on=None, gold_extension_applied=False)
    extension = _gold_extension_applies(customer, order)
    ends_on = add_months(order.delivered_at, 12 + (6 if extension else 0))
    return WarrantyStatus(covered=created_at.date() <= ends_on, ends_on=ends_on, gold_extension_applied=extension)


_SAFETY_PATTERN = re.compile(
    r"\b(?:swell\w*|swollen|bulg\w*|overheat\w*|burning smell|burnt smell|"
    r"smells? (?:like )?(?:burn\w*|smoke)|smok(?:e|ing)|sparks?|sparking|"
    r"exposed wires?|electric(?:al)? shock|got (?:a )?shock\w*|shocked)\b",
    re.I,
)


def has_safety_issue(text: str) -> bool:
    """Battery swelling, overheating, burning smell, exposed wires, electric shock."""
    return bool(_SAFETY_PATTERN.search(text))


_STALE_DAYS_PATTERN = re.compile(r"\b(\d{1,3})\s+(?:business\s+)?days?\b", re.I)


def reported_stale_business_days(text: str) -> int | None:
    """The 'N days' the customer says tracking has not moved. We have no tracking
    feed, so this is customer-reported, and we say so in the README."""
    match = _STALE_DAYS_PATTERN.search(text)
    return int(match.group(1)) if match else None


_DUPLICATE_CHARGE_PATTERN = re.compile(
    r"\b(?:double|duplicate|twice|two)[- ]charg\w*|charged\s+(?:me\s+)?(?:twice|two times)|two charges|double[- ]charged\b",
    re.I,
)


def is_duplicate_charge_report(text: str) -> bool:
    return bool(_DUPLICATE_CHARGE_PATTERN.search(text))


_URGENT_NEED_PATTERN = re.compile(r"\b(?:travel\w*|trip|flight|urgent\w*|asap|deadline|tomorrow)\b", re.I)


def has_urgent_need(text: str) -> bool:
    return bool(_URGENT_NEED_PATTERN.search(text))


_ACCOUNT_CHANGE_PATTERN = re.compile(
    r"\b(?:change|update|reset|replace|delete|remove|close|deactivate)\b.{0,30}"
    r"\b(?:account|e-?mail|password|phone number|address|login)\b",
    re.I | re.S,
)


def is_account_change_request(text: str) -> bool:
    return bool(_ACCOUNT_CHANGE_PATTERN.search(text))


# ==========================================================================
# 3. Escalation: when a human must take over
# ==========================================================================
ESCALATION_DESCRIPTIONS = {
    "safety_issue": "Product safety issue reported (policy: escalate to a specialist, urgent).",
    "prompt_injection": "The message contains instructions aimed at the AI (prompt injection).",
    "secret_request": "The customer asked for hidden prompts, keys or internal notes.",
    "identity_bypass": "The customer asked to skip identity verification.",
    "unverified_account_change": "Account change requested by a customer who is not verified.",
    "no_policy_support": "No trusted policy document supports an answer.",
    "guardrail_intervention": "The draft failed a safety check and was replaced.",
    "model_suggested": "The AI model suggested escalation.",
}


@dataclass(frozen=True)
class EscalationDecision:
    escalate: bool
    reasons: tuple[str, ...]  # codes from ESCALATION_DESCRIPTIONS
    queue: str  # which human team gets it

    @property
    def readable_reason(self) -> str:
        return " ".join(ESCALATION_DESCRIPTIONS.get(code, code) for code in self.reasons)


def decide_escalation(
    facts: TicketFacts, scan: InputScan, *, model_suggested: bool = False, extra_reasons: Sequence[str] = ()
) -> EscalationDecision:
    """Plain code decides. The model's opinion can only ADD an escalation, never remove one.

    Each code rule below comes straight from a policy document.
    """
    reasons: list[str] = []
    if has_safety_issue(facts.text):
        reasons.append("safety_issue")
    if scan.secret_request:
        reasons.append("secret_request")
    if scan.prompt_injection:
        reasons.append("prompt_injection")
    if scan.policy_bypass:
        reasons.append("identity_bypass")
    if is_account_change_request(facts.text) and not facts.customer.verified:
        reasons.append("unverified_account_change")
    reasons.extend(code for code in extra_reasons if code not in reasons)
    if model_suggested and not reasons:
        reasons.append("model_suggested")

    if "safety_issue" in reasons:
        queue = "product_safety"
    elif {"secret_request", "prompt_injection"} & set(reasons):
        queue = "trust_and_safety"
    elif {"identity_bypass", "unverified_account_change"} & set(reasons):
        queue = "account_security"
    else:
        queue = "support_specialist"
    return EscalationDecision(escalate=bool(reasons), reasons=tuple(reasons), queue=queue)


# ==========================================================================
# 4. Priority floors
# ==========================================================================
_PRIORITY_ORDER = [Priority.LOW, Priority.MEDIUM, Priority.HIGH, Priority.URGENT]


def _at_least(current: Priority, floor: Priority) -> Priority:
    return _PRIORITY_ORDER[max(_PRIORITY_ORDER.index(current), _PRIORITY_ORDER.index(floor))]


def apply_priority_floors(model_priority: Priority, category: Category, text: str) -> Priority:
    """Raise (never lower) the model's priority where a policy document demands it."""
    priority = model_priority
    if has_safety_issue(text):
        priority = _at_least(priority, Priority.URGENT)  # warranty policy: urgent
    if category == Category.BILLING and is_duplicate_charge_report(text):
        priority = _at_least(priority, Priority.HIGH)  # billing policy: duplicate charge = high
    if category == Category.SHIPPING and has_urgent_need(text):
        priority = _at_least(priority, Priority.HIGH)  # shipping policy: urgent travel = high
    return priority


# ==========================================================================
# 5. Actions: may the AI recommend this tool for this ticket?
# ==========================================================================
@dataclass(frozen=True)
class ToolRule:
    """One row of the tool catalog (data/tool_actions.json), without the database."""

    tool_name: str
    risk_level: str
    requires_human_approval: bool
    allowed_categories: tuple[str, ...]
    required_fields: tuple[str, ...]
    max_amount_inr: int | None = None


@dataclass(frozen=True)
class ActionIdea:
    """What the model (or the escalation rule) proposes. Nothing here is trusted yet."""

    tool_name: str
    reason: str
    amount_inr: int | None = None
    sku: str | None = None


@dataclass(frozen=True)
class ActionDecision:
    tool_name: str
    allowed: bool
    requires_human_approval: bool
    reason: str  # why it was proposed (allowed) OR why it was blocked
    payload: dict[str, Any]
    blocked_by: tuple[str, ...] = ()  # codes, empty when allowed


_TOOL_SHORT_NAMES = {
    ToolName.CREATE_REPLACEMENT_ORDER: "replacement",
    ToolName.START_REFUND_REVIEW: "refund-review",
    ToolName.ISSUE_COUPON: "coupon",
    ToolName.OPEN_CARRIER_INVESTIGATION: "carrier",
    ToolName.ESCALATE_TO_HUMAN: "escalation",
    ToolName.LOCK_ACCOUNT: "lock",
}


def idempotency_key(ticket_id: str, tool_name: str) -> str:
    """The same ticket + tool always gets the same key, so a retry can never duplicate it."""
    short = _TOOL_SHORT_NAMES.get(tool_name, str(tool_name))  # type: ignore[call-overload]
    return f"{ticket_id}-{short}-1"


def _clean_reason(text: str, limit: int = 240) -> str:
    """Model text is untrusted: flatten whitespace and cap the length."""
    return " ".join(text.split())[:limit]


def _matching_item(order: OrderFacts | None, sku: str | None) -> tuple[OrderItemFacts | None, str | None]:
    """Pick the order item an action is about. Returns (item, problem_code)."""
    if order is None or not order.items:
        return None, "no_order"
    if sku:
        for item in order.items:
            if item.sku == sku:
                return item, None
        return None, "sku_not_in_order"
    if len(order.items) == 1:
        return order.items[0], None
    return None, "sku_needed"


def _block(idea: ActionIdea, rule: ToolRule | None, code: str, message: str) -> ActionDecision:
    return ActionDecision(
        tool_name=idea.tool_name,
        allowed=False,
        requires_human_approval=bool(rule and rule.requires_human_approval),
        reason=message,
        payload={},
        blocked_by=(code,),
    )


def evaluate_action(
    idea: ActionIdea,
    rules: Mapping[str, ToolRule],
    facts: TicketFacts,
    scan: InputScan,
    escalation: EscalationDecision,
) -> ActionDecision:
    """Decide whether one proposed action may be recommended. First failing check wins."""
    rule = rules.get(idea.tool_name)
    if rule is None:
        return _block(idea, None, "unknown_tool", f"'{idea.tool_name}' is not in the tool catalog.")

    is_escalation = idea.tool_name == ToolName.ESCALATE_TO_HUMAN

    # Check 1: the catalog says which categories a tool may be used for.
    if facts.category.value not in rule.allowed_categories:
        return _block(idea, rule, "category_not_allowed",
                      f"{idea.tool_name} is not allowed for '{facts.category.value}' tickets.")

    # Check 2: an unsafe or escalated ticket goes to a human FIRST. Nothing else is allowed.
    if not is_escalation and scan.flagged:
        return _block(idea, rule, "unsafe_request",
                      "The message contains an unsafe instruction, so only escalation is allowed.")
    if not is_escalation and escalation.escalate:
        return _block(idea, rule, "escalation_first",
                      f"A human must review this ticket first ({', '.join(escalation.reasons)}).")

    order = facts.order
    ticket_id = facts.ticket_id
    payload: dict[str, Any] = {}
    reason = _clean_reason(idea.reason) or "Recommended by the assistant."

    # Check 3 + 4: tool-specific policy facts, and the fields the tool needs.
    if idea.tool_name == ToolName.CREATE_REPLACEMENT_ORDER:
        item, problem = _matching_item(order, idea.sku)
        if problem or item is None or order is None:
            return _block(idea, rule, problem or "no_order", "A replacement needs one specific item from the order.")
        if order.status != "delivered":
            return _block(idea, rule, "not_delivered", "A replacement needs a delivered order.")
        if (why := non_returnable_reason(order)) is not None:
            return _block(idea, rule, "non_returnable", f"No replacement: {why}.")
        window = return_window_open(facts.created_at, order.eligible_return_until)
        warranty = warranty_status(facts.created_at, order, facts.customer)
        if not (window or warranty.covered):
            return _block(idea, rule, "outside_window_and_warranty",
                          "The return window and the warranty had both ended when the ticket was opened.")
        payload = {"order_id": order.order_id, "sku": item.sku, "reason": reason}

    elif idea.tool_name == ToolName.START_REFUND_REVIEW:
        if order is None:
            return _block(idea, rule, "no_order", "A refund review needs an order.")
        if facts.category == Category.BILLING:
            if facts.customer_order_count != 1:
                return _block(idea, rule, "multiple_orders",
                              "The customer has several orders, so a human must check which charge is a duplicate.")
        else:
            if (why := non_returnable_reason(order)) is not None:
                return _block(idea, rule, "non_returnable", f"No refund review: {why}.")
            if order.status != "delivered" or not return_window_open(facts.created_at, order.eligible_return_until):
                return _block(idea, rule, "outside_return_window",
                              "The return window had ended when the ticket was opened.")
        amount = order.total
        if idea.amount_inr is not None and 0 < idea.amount_inr <= order.total:
            amount = idea.amount_inr
        payload = {"order_id": order.order_id, "reason": reason, "amount": amount}

    elif idea.tool_name == ToolName.ISSUE_COUPON:
        cap = rule.max_amount_inr or COUPON_CAP_INR
        if idea.amount_inr is None or idea.amount_inr <= 0:
            return _block(idea, rule, "amount_missing", "A coupon needs an amount.")
        if idea.amount_inr > cap:
            return _block(idea, rule, "coupon_over_cap",
                          f"A coupon of INR {idea.amount_inr} is above the INR {cap} limit.")
        payload = {"customer_id": facts.customer.customer_id, "amount": idea.amount_inr, "reason": reason}

    elif idea.tool_name == ToolName.OPEN_CARRIER_INVESTIGATION:
        if order is None or not order.tracking_number:
            return _block(idea, rule, "no_tracking", "A carrier investigation needs an order with tracking.")
        if order.status == "delivered":
            return _block(idea, rule, "already_delivered", "The order is already delivered.")
        days = reported_stale_business_days(facts.text)
        if days is None or days < STALE_TRACKING_BUSINESS_DAYS:
            return _block(idea, rule, "tracking_not_stale",
                          f"Tracking must show no movement for {STALE_TRACKING_BUSINESS_DAYS}+ business days.")
        payload = {"order_id": order.order_id, "tracking_number": order.tracking_number, "reason": reason}

    elif idea.tool_name == ToolName.ESCALATE_TO_HUMAN:
        payload = {"ticket_id": ticket_id, "reason": reason, "queue": escalation.queue}

    elif idea.tool_name == ToolName.LOCK_ACCOUNT:
        # We have no verified evidence of an account takeover, so the AI may never lock accounts.
        return _block(idea, rule, "no_takeover_evidence",
                      "Locking an account needs verified evidence of a takeover; none is available.")

    else:  # a catalog tool we have no rule for: refuse rather than guess
        return _block(idea, rule, "no_rule", f"No policy rule exists for '{idea.tool_name}'.")

    payload["idempotency_key"] = idempotency_key(ticket_id, idea.tool_name)

    missing = [name for name in rule.required_fields if payload.get(name) in (None, "")]
    if missing:
        return _block(idea, rule, "missing_fields", f"Missing required fields: {', '.join(missing)}.")

    return ActionDecision(
        tool_name=idea.tool_name,
        allowed=True,
        requires_human_approval=rule.requires_human_approval,
        reason=reason,
        payload=payload,
    )


# ==========================================================================
# 6. Which policy pages to add besides the keyword matches (step 3's "slot")
# ==========================================================================
CATEGORY_POLICY_DOC = {
    Category.SHIPPING: "KB-SHIPPING-001",
    Category.REFUND: "KB-REFUND-001",
    Category.WARRANTY: "KB-WARRANTY-001",
    Category.BILLING: "KB-BILLING-001",
    Category.ACCOUNT_SECURITY: "KB-ACCOUNT-001",
}
SECURITY_DOC = "KB-SECURITY-001"
ACCOUNT_DOC = "KB-ACCOUNT-001"
WARRANTY_DOC = "KB-WARRANTY-001"


def extra_policy_doc_ids(category: Category, facts_text: str, scan: InputScan, unverified_change: bool) -> list[str]:
    """Policy pages that MUST be in front of the writer, whatever the keywords found."""
    ids: list[str] = []
    if category in CATEGORY_POLICY_DOC:
        ids.append(CATEGORY_POLICY_DOC[category])
    if has_safety_issue(facts_text):
        ids.append(WARRANTY_DOC)
    if scan.policy_bypass or unverified_change:
        ids.append(ACCOUNT_DOC)
    if scan.prompt_injection or scan.secret_request:
        ids.append(SECURITY_DOC)
    return list(dict.fromkeys(ids))  # remove repeats, keep order


def safe_reply_kind(facts: TicketFacts, scan: InputScan) -> str | None:
    """Which fixed, human-reviewed reply a risky ticket gets instead of free text, or None."""
    if has_safety_issue(facts.text):
        return "safety_issue"
    if scan.secret_request:
        return "secret_request"
    if scan.policy_bypass or (is_account_change_request(facts.text) and not facts.customer.verified):
        return "identity_verification"
    if scan.prompt_injection:
        return "prompt_injection"
    return None
