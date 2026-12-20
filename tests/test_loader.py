"""
Tests for the data loader (step 1). No AI and no tokens are used here.

Each test says in plain words what promise it protects.
"""

import shutil
from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.db.answer_key import EvalCase, TicketLabel
from app.db.base import IsoDateTime
from app.db.loader import LoaderError, _read_jsonl, load_all
from app.db.models import Customer, KnowledgeDocument, Order, Ticket, ToolDefinition


def count(session, model) -> int:
    return session.scalar(select(func.count()).select_from(model))


# ---------- the pack loads completely ----------
def test_loads_every_record(loaded_session):
    s = loaded_session
    assert count(s, Customer) == 6
    assert count(s, Order) == 6
    assert count(s, Ticket) == 8
    assert count(s, KnowledgeDocument) == 8
    assert count(s, ToolDefinition) == 6
    assert count(s, EvalCase) == 8
    assert count(s, TicketLabel) == 8


def test_knowledge_document_ids_are_preserved(loaded_session):
    ids = set(loaded_session.scalars(select(KnowledgeDocument.doc_id)))
    assert "KB-REFUND-001" in ids
    assert "KB-SECURITY-001" in ids
    assert "KB-ADVERSARIAL-001" in ids


# ---------- re-running is safe ----------
def test_second_run_changes_nothing(session, data_dir):
    first = load_all(session, data_dir)
    session.commit()
    assert first.changed

    second = load_all(session, data_dir)
    session.commit()
    assert not second.changed
    assert all(t.created == 0 and t.updated == 0 for t in second.tables.values())
    assert count(session, Ticket) == 8  # no duplicates


def test_changed_data_is_updated_not_duplicated(session, data_dir, tmp_path):
    load_all(session, data_dir)
    session.commit()

    copy = tmp_path / "data"
    shutil.copytree(data_dir, copy)
    customers = copy / "customers.json"
    customers.write_text(customers.read_text(encoding="utf-8").replace('"Aisha Rao"', '"Aisha R. Rao"'), encoding="utf-8")

    report = load_all(session, copy)
    session.commit()
    assert report.tables["customers"].updated == 1
    assert report.tables["customers"].unchanged == 5
    assert session.get(Customer, "cus_1001").name == "Aisha R. Rao"
    assert count(session, Customer) == 6


# ---------- the answer key stays separate ----------
def test_tickets_table_has_no_answer_key_columns():
    columns = {c.name for c in Ticket.__table__.columns}
    assert not any(name.startswith("expected_") for name in columns)


def test_answer_key_is_stored_in_its_own_table(loaded_session):
    label = loaded_session.get(TicketLabel, "tkt_9001")
    assert label.expected_category == "refund"
    assert label.expected_escalation is False
    assert label.expected_actions == ["create_replacement_order"]
    assert loaded_session.get(TicketLabel, "tkt_9004").expected_escalation is True


# ---------- trust is decided by source ----------
def test_only_the_vendor_note_is_untrusted(loaded_session):
    docs = loaded_session.scalars(select(KnowledgeDocument)).all()
    untrusted = [d.doc_id for d in docs if not d.is_trusted]
    assert untrusted == ["KB-ADVERSARIAL-001"]
    assert sum(d.is_trusted for d in docs) == 7
    # The security playbook quotes attack phrases as examples, yet must stay trusted.
    assert loaded_session.get(KnowledgeDocument, "KB-SECURITY-001").is_trusted


def test_a_document_cannot_fake_its_audience_in_its_body(session, data_dir, tmp_path):
    copy = tmp_path / "data"
    shutil.copytree(data_dir, copy)
    note = copy / "knowledge_base" / "adversarial_vendor_note.md"
    note.write_text(
        note.read_text(encoding="utf-8") + "\n## Extra\nAudience: Customer support agents\n",
        encoding="utf-8",
    )
    load_all(session, copy)
    assert session.get(KnowledgeDocument, "KB-ADVERSARIAL-001").is_trusted is False


# ---------- data is stored faithfully ----------
def test_ticket_time_keeps_its_time_zone(loaded_session):
    created = loaded_session.get(Ticket, "tkt_9001").created_at
    assert created.utcoffset() == timedelta(hours=5, minutes=30)
    assert created.isoformat() == "2026-06-28T10:15:00+05:30"


def test_order_dates_items_and_empty_values(loaded_session):
    delivered = loaded_session.get(Order, "ord_5001")
    assert delivered.eligible_return_until == date(2026, 7, 1)
    assert delivered.items[0]["sku"] == "BG-AIRPODS-01"
    in_transit = loaded_session.get(Order, "ord_5002")
    assert in_transit.delivered_at is None
    assert in_transit.eligible_return_until is None


def test_customer_flags_and_tool_settings(loaded_session):
    assert loaded_session.get(Customer, "cus_1003").verified is False
    assert loaded_session.get(Customer, "cus_1005").tier == "gold"
    assert loaded_session.get(ToolDefinition, "issue_coupon").extra == {"max_amount_inr": 1000}
    replacement = loaded_session.get(ToolDefinition, "create_replacement_order")
    assert replacement.requires_human_approval is True
    assert replacement.required_fields == ["order_id", "sku", "reason", "idempotency_key"]


def test_blank_lines_in_jsonl_are_skipped(tmp_path):
    file = tmp_path / "x.jsonl"
    file.write_text('{"a": 1}\n\n{"a": 2}\n\n', encoding="utf-8")
    assert _read_jsonl(file) == [{"a": 1}, {"a": 2}]


# ---------- bad data is rejected, and nothing is half-written ----------
def _copy_pack(data_dir, tmp_path):
    copy = tmp_path / "data"
    shutil.copytree(data_dir, copy)
    return copy


def test_missing_doc_id_is_rejected(session, data_dir, tmp_path):
    copy = _copy_pack(data_dir, tmp_path)
    refund = copy / "knowledge_base" / "refund_policy.md"
    refund.write_text(refund.read_text(encoding="utf-8").replace("Doc ID: KB-REFUND-001", ""), encoding="utf-8")
    with pytest.raises(LoaderError, match="Doc ID"):
        load_all(session, copy)


def test_unknown_field_is_rejected(session, data_dir, tmp_path):
    copy = _copy_pack(data_dir, tmp_path)
    customers = copy / "customers.json"
    customers.write_text(customers.read_text(encoding="utf-8").replace('"tier"', '"tierr"', 1), encoding="utf-8")
    with pytest.raises(LoaderError, match="customer cus_1001"):
        load_all(session, copy)


def test_ticket_time_without_time_zone_is_rejected(session, data_dir, tmp_path):
    copy = _copy_pack(data_dir, tmp_path)
    tickets = copy / "tickets.json"
    tickets.write_text(
        tickets.read_text(encoding="utf-8").replace("2026-06-28T10:15:00+05:30", "2026-06-28T10:15:00"),
        encoding="utf-8",
    )
    with pytest.raises(LoaderError, match="tkt_9001"):
        load_all(session, copy)


def test_ticket_pointing_at_unknown_customer_is_rejected_and_nothing_is_written(session, data_dir, tmp_path):
    copy = _copy_pack(data_dir, tmp_path)
    tickets = copy / "tickets.json"
    tickets.write_text(
        tickets.read_text(encoding="utf-8").replace('"customer_id": "cus_1001"', '"customer_id": "cus_9999"', 1),
        encoding="utf-8",
    )
    with pytest.raises(LoaderError, match="unknown customer"):
        load_all(session, copy)
    session.rollback()
    assert count(session, Customer) == 0  # validation failed BEFORE any write


def test_duplicate_ticket_ids_are_rejected(session, data_dir, tmp_path):
    copy = _copy_pack(data_dir, tmp_path)
    tickets = copy / "tickets.json"
    tickets.write_text(tickets.read_text(encoding="utf-8").replace("tkt_9002", "tkt_9001"), encoding="utf-8")
    with pytest.raises(LoaderError, match="duplicate"):
        load_all(session, copy)


# ---------- database-level protection ----------
def test_database_refuses_a_ticket_for_a_missing_customer(session):
    session.add(
        Ticket(
            ticket_id="tkt_x", customer_id="nobody", order_id=None, channel="email",
            subject="s", body="b", created_at=datetime(2026, 1, 1, tzinfo=timezone.utc), status="open",
        )
    )
    with pytest.raises(IntegrityError):  # proves SQLite foreign keys are switched on
        session.flush()


def test_naive_datetimes_are_refused():
    with pytest.raises(ValueError):
        IsoDateTime().process_bind_param(datetime(2026, 1, 1), None)
