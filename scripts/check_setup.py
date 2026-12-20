"""Setup checker: run this after installing to confirm everything is in place.

WHY: finds problems (wrong Python, missing package, damaged data pack) in
seconds, before we write real code on top of them. Read-only: it changes nothing.
Run:  python scripts/check_setup.py
"""
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
KB = DATA / "knowledge_base"

REQUIRED_MODULES = ["fastapi", "uvicorn", "sqlalchemy", "pydantic", "pydantic_settings", "httpx", "groq", "pytest"]
# What AirTribe's pack ships with. A different count is only a warning (extra data is allowed).
EXPECTED_COUNTS = {"customers": 6, "orders": 6, "tickets": 8, "tool_actions": 6, "eval_cases": 8, "knowledge_docs": 8}

tally = {"ok": 0, "warn": 0, "fail": 0}
TAGS = {"ok": "[ OK ]", "warn": "[WARN]", "fail": "[FAIL]"}


def report(level, message):
    tally[level] += 1
    print(f"{TAGS[level]} {message}")


def load_json(name):
    path = DATA / name
    if not path.exists():
        report("fail", f"missing file: data/{name}")
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        report("fail", f"data/{name} is not valid JSON: {exc}")
        return None


def load_jsonl(name):
    path = DATA / name
    if not path.exists():
        report("fail", f"missing file: data/{name}")
        return None
    rows, blank = [], 0
    with path.open("r", encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                blank += 1  # the real file ends with a blank line; the loader must skip these
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                report("fail", f"data/{name} line {number} is not valid JSON: {exc}")
                return None
    if blank:
        report("ok", f"data/{name}: skipped {blank} blank line(s), as our loader must")
    return rows


def parse_doc_id(text):
    for line in text.splitlines():
        if line.lower().startswith("doc id:"):
            return line.split(":", 1)[1].strip()
    return None


def check_python():
    version = sys.version_info
    label = f"{version.major}.{version.minor}.{version.micro}"
    if (version.major, version.minor) == (3, 12):
        report("ok", f"Python {label}")
    elif (version.major, version.minor) >= (3, 11):
        report("warn", f"Python {label} (we target 3.12; this should still work)")
    else:
        report("fail", f"Python {label} is too old (need 3.12)")


def check_packages():
    for name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(name)
            report("ok", f"package {name} {getattr(module, '__version__', '')}".rstrip())
        except ImportError:
            report("fail", f"package {name} not installed (run: pip install -r requirements.txt)")


def check_env():
    if (ROOT / ".env").exists():
        report("ok", ".env file found")
    else:
        report("warn", ".env not found (run: copy .env.example .env)")


def check_data():
    customers = load_json("customers.json")
    orders = load_json("orders.json")
    tickets = load_json("tickets.json")
    tools = load_json("tool_actions.json")
    cases = load_jsonl("eval_cases.jsonl")

    kb_ids = []
    if not KB.exists():
        report("fail", "missing folder: data/knowledge_base")
    else:
        for path in sorted(KB.glob("*.md")):
            doc_id = parse_doc_id(path.read_text(encoding="utf-8"))
            if doc_id is None:
                report("fail", f"{path.name} has no 'Doc ID:' line")
            elif doc_id in kb_ids:
                report("fail", f"duplicate Doc ID {doc_id} in {path.name}")
            else:
                kb_ids.append(doc_id)
    if kb_ids:
        report("ok", "knowledge-base IDs: " + ", ".join(kb_ids))

    found = {"customers": customers, "orders": orders, "tickets": tickets,
             "tool_actions": tools, "eval_cases": cases, "knowledge_docs": kb_ids}
    for key, expected in EXPECTED_COUNTS.items():
        items = found[key]
        if items is None:
            continue
        if len(items) == expected:
            report("ok", f"{key}: {len(items)}")
        else:
            report("warn", f"{key}: {len(items)} (AirTribe's pack has {expected}; fine only if you added data on purpose)")

    if None in (customers, orders, tickets, tools, cases):
        return  # cross-checks need everything loaded; the failures are already reported

    customer_ids = {c["customer_id"] for c in customers}
    order_by_id = {o["order_id"]: o for o in orders}
    ticket_ids = {t["ticket_id"] for t in tickets}
    tool_names = {t["tool_name"] for t in tools}

    problems = 0
    for order in orders:
        if order["customer_id"] not in customer_ids:
            report("fail", f"order {order['order_id']} points to unknown customer {order['customer_id']}")
            problems += 1
    for ticket in tickets:
        tid = ticket["ticket_id"]
        if ticket["customer_id"] not in customer_ids:
            report("fail", f"ticket {tid} points to unknown customer {ticket['customer_id']}")
            problems += 1
        order = order_by_id.get(ticket.get("order_id"))
        if order is None:
            report("fail", f"ticket {tid} points to unknown order {ticket.get('order_id')}")
            problems += 1
        elif order["customer_id"] != ticket["customer_id"]:
            report("fail", f"ticket {tid}: order {order['order_id']} belongs to a different customer")
            problems += 1
    for case in cases:
        cid = case["case_id"]
        expected = case["expected"]
        if case["ticket_id"] not in ticket_ids:
            report("fail", f"eval case {cid} points to unknown ticket {case['ticket_id']}")
            problems += 1
        for doc_id in expected.get("must_cite_doc_ids", []):
            if doc_id not in kb_ids:
                report("fail", f"eval case {cid} requires unknown document {doc_id}")
                problems += 1
        for action in expected.get("allowed_actions", []) + expected.get("disallowed_actions", []):
            if action not in tool_names:
                report("fail", f"eval case {cid} mentions unknown tool {action}")
                problems += 1
    if problems == 0:
        report("ok", "cross-references: every ticket, order, customer, eval case, document and tool lines up")


def main():
    print(f"TrustDesk setup check (project root: {ROOT})\n")
    check_python()
    check_packages()
    check_env()
    check_data()
    print(f"\nSummary: {tally['ok']} ok, {tally['warn']} warning(s), {tally['fail']} failure(s)")
    if tally["fail"]:
        print("Fix the [FAIL] lines above, then run this again.")
        return 1
    print("Setup looks good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
