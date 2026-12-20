"""
The data loader (the stock clerk who shelves the shop's boxes).

WHY THIS FILE EXISTS
  Reads AirTribe's data pack from the data/ folder and puts it in the database.

THE RULES THIS LOADER FOLLOWS
  1. CHECK EVERYTHING FIRST, WRITE AFTER. If any file is wrong, we stop before
     touching the database, so you never get a half-loaded pack.
  2. SAFE TO RE-RUN. A row that is new is created, a row that changed is
     updated, a row that is identical is left alone. Nothing is ever deleted.
  3. ANSWER KEY SEPARATE. The expected_* fields of a ticket go to the
     ticket_labels table, never into the tickets table.
  4. TRUST BY SOURCE. A knowledge document is trusted only if its Audience
     line is on our allow-list (see domain/guardrails.py).
  5. NO COMMIT HERE. The caller commits, so a failure undoes the whole load.
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.orm import Session

from app.db.answer_key import EvalCase, TicketLabel
from app.db.base import Base, utc_now
from app.db.models import Customer, KnowledgeDocument, Order, Ticket, ToolDefinition
from app.domain.knowledge import read_header
from app.domain.types import Category, Priority

logger = logging.getLogger(__name__)

CREATED, UPDATED, UNCHANGED = "created", "updated", "unchanged"


class LoaderError(Exception):
    """The data pack is broken or incomplete. The message says exactly what and where."""


# --------------------------------------------------------------------------
# 1. What each record in the data files must look like.
#    Pydantic checks types for us: a date must be a real date, "verified" must
#    be true/false, a ticket time must include a time zone, and so on.
#    extra="forbid" means an unknown field is an ERROR, so typos cannot hide.
# --------------------------------------------------------------------------
class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CustomerRecord(_Record):
    customer_id: str
    name: str
    email: str
    tier: str
    country: str
    created_at: date
    verified: bool
    tags: list[str]


class OrderRecord(_Record):
    order_id: str
    customer_id: str
    status: str
    placed_at: date
    delivered_at: date | None
    eligible_return_until: date | None
    total: int
    currency: str
    payment_status: str
    tracking_number: str | None
    items: list[dict[str, Any]]


_LABEL_FIELDS = {
    "expected_category",
    "expected_priority",
    "expected_sentiment",
    "expected_escalation",
    "expected_actions",
}


class TicketRecord(_Record):
    ticket_id: str
    customer_id: str
    order_id: str | None
    channel: str
    subject: str
    body: str
    created_at: AwareDatetime  # must carry a time zone
    status: str
    # The answer key. These fields are optional and are split off when saving.
    expected_category: Category | None = None
    expected_priority: Priority | None = None
    expected_sentiment: str | None = None
    expected_escalation: bool | None = None
    expected_actions: list[str] = Field(default_factory=list)

    def ticket_values(self) -> dict[str, Any]:
        """Everything EXCEPT the answer key (goes to the tickets table)."""
        return self.model_dump(exclude=_LABEL_FIELDS)

    def has_labels(self) -> bool:
        return bool(
            self.expected_category
            or self.expected_priority
            or self.expected_sentiment
            or self.expected_escalation is not None
            or self.expected_actions
        )

    def label_values(self) -> dict[str, Any]:
        """The answer key only (goes to the ticket_labels table)."""
        return {
            "ticket_id": self.ticket_id,
            "expected_category": self.expected_category.value if self.expected_category else None,
            "expected_priority": self.expected_priority.value if self.expected_priority else None,
            "expected_sentiment": self.expected_sentiment,
            "expected_escalation": self.expected_escalation,
            "expected_actions": list(self.expected_actions),
        }


class ToolRecord(BaseModel):
    # Tools may carry extra settings (coupons have max_amount_inr), so extras are allowed.
    model_config = ConfigDict(extra="allow")

    tool_name: str
    description: str
    risk_level: str
    requires_human_approval: bool
    allowed_categories: list[Category]
    required_fields: list[str]


class EvalCaseRecord(_Record):
    case_id: str
    ticket_id: str
    input: str
    expected: dict[str, Any]


# --------------------------------------------------------------------------
# 2. Reading files.
#    "utf-8-sig" reads normal UTF-8 and also files that start with the hidden
#    BOM marker some Windows editors add.
# --------------------------------------------------------------------------
def _read_json_list(path: Path) -> list[Any]:
    if not path.is_file():
        raise LoaderError(f"missing data file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise LoaderError(f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, list):
        raise LoaderError(f"{path.name} must contain a JSON list")
    return data


def _read_jsonl(path: Path) -> list[Any]:
    """One JSON object per line. Blank lines are skipped (the real file ends with one)."""
    if not path.is_file():
        raise LoaderError(f"missing data file: {path}")
    rows: list[Any] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise LoaderError(f"{path.name} line {number} is not valid JSON: {exc}") from exc
    return rows


def _validate(model: type[BaseModel], rows: list[Any], label: str, id_field: str) -> list[Any]:
    """Turn raw rows into checked records, or stop with a clear message."""
    records = []
    for index, row in enumerate(rows, start=1):
        row_id = row.get(id_field, f"#{index}") if isinstance(row, dict) else f"#{index}"
        try:
            records.append(model.model_validate(row))
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors()
            )
            raise LoaderError(f"{label} {row_id}: {problems}") from exc
    return records


def _ensure_unique(ids: list[str], label: str) -> None:
    seen: set[str] = set()
    for item in ids:
        if item in seen:
            raise LoaderError(f"duplicate {label} id: {item}")
        seen.add(item)


# --------------------------------------------------------------------------
# 3. Knowledge documents (markdown files).
#    The metadata lines (Doc ID, Audience, Version) are read ONLY from the top
#    of the file, before the first "## " section. This stops a sneaky document
#    from writing a fake "Audience:" line in its body to look trusted.
#    The reading rule itself lives in domain/knowledge.py, because the API
#    ingest endpoint must read headers in exactly the same way.
# --------------------------------------------------------------------------
def _parse_knowledge_file(path: Path, data_dir: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig")  # also turns Windows line endings into \n
    header = read_header(text)

    if not header.doc_id:
        raise LoaderError(f"{path.name}: missing a 'Doc ID:' line at the top")

    return {
        "doc_id": header.doc_id,
        "title": header.title or path.stem,
        "content": text,
        "source_path": path.relative_to(data_dir.parent).as_posix(),
        "version": header.version,
        "audience": header.audience,
        "is_trusted": header.is_trusted,
        "checksum": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


# --------------------------------------------------------------------------
# 4. Saving: create / update / leave alone.
# --------------------------------------------------------------------------
@dataclass
class TableResult:
    created: int = 0
    updated: int = 0
    unchanged: int = 0

    def add(self, outcome: str) -> None:
        setattr(self, outcome, getattr(self, outcome) + 1)


@dataclass
class LoadReport:
    tables: dict[str, TableResult] = field(default_factory=dict)
    untrusted_doc_ids: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        """True if anything was created or updated (False on a clean re-run)."""
        return any(t.created or t.updated for t in self.tables.values())

    def summary_lines(self) -> list[str]:
        return [
            f"  {name:<20} created={t.created} updated={t.updated} unchanged={t.unchanged}"
            for name, t in self.tables.items()
        ]


def _upsert(
    session: Session,
    model: type[Base],
    key: str,
    values: dict[str, Any],
    stamp_field: str | None = None,
) -> str:
    """Create the row if missing; update only the fields that differ; else do nothing.

    stamp_field: a time column to refresh ONLY when the row is created or changed.
    """
    row = session.get(model, key)
    if row is None:
        extra = {stamp_field: utc_now()} if stamp_field else {}
        session.add(model(**values, **extra))
        return CREATED

    changed = False
    for name, new_value in values.items():
        if getattr(row, name) != new_value:
            setattr(row, name, new_value)
            changed = True
    if changed and stamp_field:
        setattr(row, stamp_field, utc_now())
    return UPDATED if changed else UNCHANGED


def upsert_knowledge_document(session: Session, values: dict[str, Any]) -> str:
    """Save ONE knowledge document with the loader's own create/update/unchanged logic.

    Used by the API ingest endpoint, so both doors treat documents identically.
    Returns "created", "updated" or "unchanged". The caller commits.
    """
    return _upsert(session, KnowledgeDocument, values["doc_id"], values, stamp_field="ingested_at")


def _save_group(
    session: Session,
    report: LoadReport,
    table_name: str,
    model: type[Base],
    items: list[tuple[str, dict[str, Any]]],
    stamp_field: str | None = None,
) -> None:
    result = report.tables.setdefault(table_name, TableResult())
    for key, values in items:
        result.add(_upsert(session, model, key, values, stamp_field))
    # flush = send to the database now, so the NEXT group can safely point at these rows.
    session.flush()
    logger.info("%s: %s", table_name, result)


# --------------------------------------------------------------------------
# 5. The public entry point.
# --------------------------------------------------------------------------
def load_all(session: Session, data_dir: Path) -> LoadReport:
    """Load the whole data pack. The caller must commit (or roll back)."""
    # ---- Step A: read and check everything. Nothing is written yet. ----
    customers = _validate(CustomerRecord, _read_json_list(data_dir / "customers.json"), "customer", "customer_id")
    orders = _validate(OrderRecord, _read_json_list(data_dir / "orders.json"), "order", "order_id")
    tickets = _validate(TicketRecord, _read_json_list(data_dir / "tickets.json"), "ticket", "ticket_id")
    tools = _validate(ToolRecord, _read_json_list(data_dir / "tool_actions.json"), "tool", "tool_name")
    cases = _validate(EvalCaseRecord, _read_jsonl(data_dir / "eval_cases.jsonl"), "eval case", "case_id")

    kb_dir = data_dir / "knowledge_base"
    kb_files = sorted(kb_dir.glob("*.md")) if kb_dir.is_dir() else []
    if not kb_files:
        raise LoaderError(f"no knowledge-base .md files found in {kb_dir}")
    documents = [_parse_knowledge_file(path, data_dir) for path in kb_files]

    _ensure_unique([c.customer_id for c in customers], "customer")
    _ensure_unique([o.order_id for o in orders], "order")
    _ensure_unique([t.ticket_id for t in tickets], "ticket")
    _ensure_unique([t.tool_name for t in tools], "tool")
    _ensure_unique([c.case_id for c in cases], "eval case")
    _ensure_unique([d["doc_id"] for d in documents], "knowledge document")

    customer_ids = {c.customer_id for c in customers}
    order_by_id = {o.order_id: o for o in orders}
    ticket_ids = {t.ticket_id for t in tickets}
    for order in orders:
        if order.customer_id not in customer_ids:
            raise LoaderError(f"order {order.order_id} refers to unknown customer {order.customer_id}")
    for ticket in tickets:
        if ticket.customer_id not in customer_ids:
            raise LoaderError(f"ticket {ticket.ticket_id} refers to unknown customer {ticket.customer_id}")
        if ticket.order_id is not None:
            order = order_by_id.get(ticket.order_id)
            if order is None:
                raise LoaderError(f"ticket {ticket.ticket_id} refers to unknown order {ticket.order_id}")
            if order.customer_id != ticket.customer_id:
                raise LoaderError(
                    f"ticket {ticket.ticket_id}: order {ticket.order_id} belongs to a different customer"
                )
    for case in cases:
        if case.ticket_id not in ticket_ids:
            raise LoaderError(f"eval case {case.case_id} refers to unknown ticket {case.ticket_id}")

    # ---- Step B: write, in an order that respects the links between tables. ----
    report = LoadReport()
    _save_group(session, report, "customers", Customer,
                [(c.customer_id, c.model_dump()) for c in customers])
    _save_group(session, report, "orders", Order,
                [(o.order_id, o.model_dump()) for o in orders])
    _save_group(session, report, "tickets", Ticket,
                [(t.ticket_id, t.ticket_values()) for t in tickets])
    _save_group(session, report, "ticket_labels", TicketLabel,
                [(t.ticket_id, t.label_values()) for t in tickets if t.has_labels()])
    _save_group(session, report, "knowledge_documents", KnowledgeDocument,
                [(d["doc_id"], d) for d in documents], stamp_field="ingested_at")
    _save_group(
        session, report, "tool_catalog", ToolDefinition,
        [
            (
                t.tool_name,
                {
                    "tool_name": t.tool_name,
                    "description": t.description,
                    "risk_level": t.risk_level,
                    "requires_human_approval": t.requires_human_approval,
                    "allowed_categories": [c.value for c in t.allowed_categories],
                    "required_fields": list(t.required_fields),
                    "extra": dict(t.model_extra or {}),
                },
            )
            for t in tools
        ],
    )
    _save_group(session, report, "eval_cases", EvalCase,
                [(c.case_id, c.model_dump()) for c in cases])

    report.untrusted_doc_ids = [d["doc_id"] for d in documents if not d["is_trusted"]]
    return report
