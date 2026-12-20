"""
Guard test: only approved files may import the answer-key tables.

WHY: the answer key (expected labels, eval cases) must never reach the AI path.
This test reads every file in app/ and FAILS if a file outside the allowed list
imports app/db/answer_key.py. It makes the promise checkable by a machine.
"""

import ast

from app.config import ROOT

ALLOWED = {
    "app/db/answer_key.py",
    "app/db/loader.py",
    "app/db/session.py",
    "app/services/eval_service.py",
}


def _imports_answer_key(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[-1] == "answer_key":
                return True
            if any(alias.name == "answer_key" for alias in node.names):
                return True
        elif isinstance(node, ast.Import):
            if any(alias.name.split(".")[-1] == "answer_key" for alias in node.names):
                return True
    return False


def test_only_approved_files_import_the_answer_key():
    offenders = []
    for path in sorted((ROOT / "app").rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if _imports_answer_key(tree) and relative not in ALLOWED:
            offenders.append(relative)
    assert offenders == [], f"These files must not touch the answer key: {offenders}"
