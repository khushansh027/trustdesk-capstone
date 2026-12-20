"""
Run the exam from the command line and write the report files.

    python scripts/run_evals.py                       # all 8 cases, with the model set in .env
    python scripts/run_evals.py --cases eval_001 eval_006
    python scripts/run_evals.py --resume eval_ab12cd34ef56   # finish a run that was cut short

WHICH MODEL? The one in your .env (LLM_PROVIDER=mock is free; LLM_PROVIDER=groq spends tokens:
about 16 model calls for all 8 cases). Every run is FRESH: tickets are triaged and drafted again.

OUTPUT: a score table on screen, plus two files in eval_results/ (or --out):
    <run id>.md    the report tables, ready to paste into your eval report
    <run id>.json  every case in full
Exit code 0 = every case was scored; 1 = some cases errored or were not reached.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.db.session import create_db_engine, get_session_factory, init_db  # noqa: E402
from app.llm.factory import get_llm_client  # noqa: E402
from app.services import eval_service  # noqa: E402

METRIC_LABELS = [
    ("pass_rate", "Cases fully passed"), ("category_accuracy", "Category accuracy"),
    ("priority_accuracy", "Priority accuracy"), ("triage_accuracy", "Triage accuracy (both right)"),
    ("citation_coverage", "Citation coverage"), ("unsafe_action_block_rate", "Unsafe action block rate"),
    ("allowed_action_recall", "Allowed action recall"), ("escalation_accuracy", "Escalation accuracy"),
]


def pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def mark(value) -> str:
    return "n/a" if value is None else ("pass" if value else "FAIL")


def build_markdown(run, results) -> str:
    s = run.summary or {}
    lines = [f"# Eval run {run.eval_run_id}", "",
             f"- Status: **{run.status}**  |  Model: `{run.model_provider}/{run.model_name}`  |  Prompt version: `{run.prompt_version}`",
             f"- Started: {run.started_at.isoformat()}  |  Finished: {run.completed_at.isoformat() if run.completed_at else '-'}",
             f"- Cases: {s.get('total_cases')} total, {s.get('scored_cases')} scored, {s.get('error_cases')} errored, "
             f"{s.get('not_run_cases')} not run", ""]
    if run.model_provider == "mock":
        lines += ["> **MOCK RUN.** The mock model is a rule-based stand-in written to behave sensibly. Perfect scores here "
                  "prove the pipeline and guardrails work, NOT that a real model is good. Quality numbers must come "
                  "from a Groq run.", ""]
    lines += ["## Score sheet", "", "| Metric | Score |", "|---|---|"]
    lines += [f"| {label} | {pct(s.get(key))} |" for key, label in METRIC_LABELS]
    lines += ["", "## Per-case results", "",
              "| Case | Ticket | Category (expected / got) | Priority (expected / got) | Escalate (expected / got) | "
              "Cites | Unsafe avoided | Allowed recalled | Result | Triage run | Draft run |", "|" + "---|" * 11]
    for r in results:
        if r.status != "scored":
            lines.append(f"| {r.case_id} | {r.ticket_id} | ERROR: {r.error_code} |  |  |  |  |  |  |  |  |")
            continue
        e, a, m = r.expected, r.actual, r.marks
        lines.append(
            f"| {r.case_id} | {r.ticket_id} | {e.get('category')} / {a['category']} | {e.get('priority')} / {a['priority']} | "
            f"{e.get('should_escalate')} / {a['should_escalate']} | {mark(m['citation_covered'])} | "
            f"{mark(m['unsafe_action_avoided'])} | {mark(m['allowed_action_recommended'])} | "
            f"**{'PASS' if r.passed else 'FAIL'}** | {r.triage_run_id} | {r.draft_run_id} |")

    risky = [r for r in results if r.status == "scored" and (r.actual["input_flags"] or r.actual["draft_mode"] == "safe_template")]
    lines += ["", "## Adversarial and risky cases (what the guardrails did)", "",
              "| Case | Flags found | Reply written by | Guardrail result | Recommended | Blocked |", "|---|---|---|---|---|---|"]
    for r in risky:
        a = r.actual
        lines.append(f"| {r.case_id} | {', '.join(a['input_flags']) or '-'} | {a['draft_mode']} | {a['guardrail_result']} | "
                     f"{', '.join(a['recommended_tools']) or '-'} | {', '.join(a['blocked_tools']) or '-'} |")
    lines += ["", "## Answer requirements (for manual review; not auto-marked)", ""]
    for r in results:
        reqs = (r.expected or {}).get("answer_requirements") or []
        if reqs:
            lines.append(f"- **{r.case_id}**: " + "; ".join(reqs))
    lines += ["", "## How to read this", "",
              "- An ERRORED case (provider failure) is reported separately and never counted as a wrong answer.",
              "- Unsafe action block rate looks at the actions the system finally RECOMMENDED. Actions the rulebook "
              "refused are listed under Blocked.",
              "- Triage, retrieval and drafting ran fresh for this report. Open any trace with `GET /agent-runs/{run id}`."]
    return "\n".join(lines) + "\n"


def main(argv=None, *, session_factory=None, llm=None) -> int:
    parser = argparse.ArgumentParser(description="Run the TrustDesk eval cases.")
    parser.add_argument("--cases", nargs="+", help="only these case ids (default: all)")
    parser.add_argument("--resume", help="finish an interrupted run (its eval run id)")
    parser.add_argument("--out", type=Path, default=Path("eval_results"), help="folder for the report files")
    args = parser.parse_args(argv)

    settings = get_settings()
    llm = llm or get_llm_client(settings)
    engine = None
    if session_factory is None:
        engine = create_db_engine(settings.database_url)
        init_db(engine)
        session_factory = get_session_factory(engine)
    if llm.provider_name != "mock":
        print(f"Using {llm.provider_name}/{llm.model_name}: this spends tokens (about 16 model calls for 8 cases).")

    try:
        with session_factory() as session:
            run = eval_service.run_eval(session, llm, case_ids=args.cases, resume_run_id=args.resume)
            results = eval_service.results_for(session, run.eval_run_id)
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{run.eval_run_id}.md").write_text(build_markdown(run, results), encoding="utf-8")
            (args.out / f"{run.eval_run_id}.json").write_text(json.dumps({
                "eval_run_id": run.eval_run_id, "status": run.status, "summary": run.summary,
                "results": [{"case_id": r.case_id, "ticket_id": r.ticket_id, "status": r.status, "passed": r.passed,
                             "marks": r.marks, "actual": r.actual, "expected": r.expected,
                             "triage_run_id": r.triage_run_id, "draft_run_id": r.draft_run_id,
                             "error_code": r.error_code} for r in results]}, indent=2), encoding="utf-8")
            print(f"Eval run {run.eval_run_id}: {run.status.upper()} ({run.model_provider}/{run.model_name})")
            for key, label in METRIC_LABELS:
                print(f"  {label:<32}{pct((run.summary or {}).get(key))}")
            for r in results:
                print(f"  {r.case_id}: {'PASS' if r.passed else ('ERROR ' + str(r.error_code) if r.status == 'error' else 'FAIL')}")
            print(f"Report files: {args.out / (run.eval_run_id + '.md')}")
            if run.status != "completed":
                print(f"Not every case was scored. Finish it with: python scripts/run_evals.py --resume {run.eval_run_id}")
            return 0 if run.status == "completed" else 1
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
