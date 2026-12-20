#!/usr/bin/env python3
"""
Command: load AirTribe's data pack into the TrustDesk database.

WHY THIS FILE EXISTS
  A one-line way to create the tables and fill them. Safe to run again and
  again: it never deletes anything and only changes rows that really changed.

RUN (from the project folder, with the virtual environment active):
  python scripts/load_data.py

OPTIONAL:
  --data-dir PATH       use a different data folder (default: ./data)
  --database-url URL    use a different database (default: from .env / settings)
"""

import argparse
import logging
import sys
from pathlib import Path

# This file lives in scripts/, so Python does not see the project root by default.
# Adding the root lets us write "from app... import ..." below, from any folder.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.db.loader import LoaderError, load_all  # noqa: E402
from app.db.session import create_db_engine, get_session_factory, init_db, session_scope  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load the TrustDesk data pack into the database.")
    parser.add_argument("--data-dir", type=Path, default=None, help="folder with the data pack")
    parser.add_argument("--database-url", default=None, help="database address")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    settings = get_settings()
    data_dir = (args.data_dir or settings.data_dir).resolve()
    engine = create_db_engine(args.database_url or settings.database_url)

    try:
        init_db(engine)  # create tables if they are missing
        factory = get_session_factory(engine)
        with session_scope(factory) as session:  # commits at the end, undoes everything on error
            report = load_all(session, data_dir)
    except LoaderError as exc:
        print(f"[FAIL] data pack problem: {exc}")
        print("Nothing was written to the database.")
        return 1
    finally:
        engine_url = engine.url.render_as_string(hide_password=True)
        engine.dispose()

    print(f"Data folder : {data_dir}")
    print(f"Database    : {engine_url}")
    print("Result:")
    for line in report.summary_lines():
        print(line)
    if report.untrusted_doc_ids:
        print(
            "Untrusted documents (never shown to the model, never cited): "
            + ", ".join(report.untrusted_doc_ids)
        )
    print("Nothing changed (already up to date)." if not report.changed else "Load complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
