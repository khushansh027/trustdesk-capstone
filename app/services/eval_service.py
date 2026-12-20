"""
The examiner (step 9): runs the exam, marks it, saves every case as it finishes.

THE ONE FILE THAT MAY READ THE ANSWER KEY (tests/test_answer_key_isolation.py enforces it).
The pipeline never sees the key: this file runs the normal pipeline FIRST, then compares.

ONE EVAL RUN, STEP BY STEP
  for each exam case (sorted by case ID):
     1. triage the ticket        } the normal pipeline, run FRESH every time, so the score
     2. write its draft reply    } describes the code and model you have right now
     3. mark the stored results against that case's answer sheet (domain/eval_metrics.py)
     4. SAVE the case result and COMMIT (progress is never held only in memory)
  then add up the score sheet.

IF SOMETHING GOES WRONG
  - The provider fails on one case (timeout, unusable output): that case is saved as an
    ERROR, not as a wrong answer, and the run carries on.
  - The provider says "rate limit / daily cap": that case is saved as an error and the run
    STOPS (carrying on would only burn more failures). Status "partial". Press the button again
    with resume_run_id: finished cases are kept and only the missing ones run.
"""

import logging
from collections.abc import Sequence
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.answer_key import EvalCase
from app.db.base import utc_now
from app.db.models import EvalCaseResult, EvalRun
from app.domain.errors import InvalidInputError, NotFoundError
from app.domain.eval_metrics import CaseActual, case_passed, mark_case, summarize
from app.domain.ids import new_id
from app.llm.base import LLMClient, ProviderError, ProviderRateLimitedError
from app.llm.prompts import PROMPT_VERSION
from app.services import draft_service, triage_service

logger = logging.getLogger(__name__)


def get_eval_run(session: Session, eval_run_id: str) -> EvalRun:
    run = session.get(EvalRun, eval_run_id)
    if run is None:
        raise NotFoundError(f"Eval run '{eval_run_id}' was not found.")
    return run


def results_for(session: Session, eval_run_id: str) -> list[EvalCaseResult]:
    return list(session.scalars(
        select(EvalCaseResult).where(EvalCaseResult.eval_run_id == eval_run_id).order_by(EvalCaseResult.case_id)))


def list_eval_runs(session: Session, limit: int = 20) -> list[EvalRun]:
    return list(session.scalars(select(EvalRun).order_by(EvalRun.started_at.desc(), EvalRun.eval_run_id).limit(limit)))


def _pick_cases(session: Session, case_ids: Sequence[str] | None) -> list[EvalCase]:
    everything = {c.case_id: c for c in session.scalars(select(EvalCase))}
    if case_ids is None:
        return [everything[k] for k in sorted(everything)]
    unknown = sorted(set(case_ids) - set(everything))
    if unknown:
        raise InvalidInputError("Unknown eval case.", [
            {"field": "case_ids", "message": f"Unknown case id: {', '.join(unknown)}"}])
    return [everything[k] for k in sorted(set(case_ids))]


def _error_row(run_id: str, case: EvalCase, code: str) -> EvalCaseResult:
    return EvalCaseResult(
        result_id=new_id("evr"), eval_run_id=run_id, case_id=case.case_id, ticket_id=case.ticket_id,
        status="error", passed=None, marks=None, actual=None, expected=case.expected,
        triage_run_id=None, draft_run_id=None, error_code=code, created_at=utc_now())


def _score_case(session: Session, llm: LLMClient, run_id: str, case: EvalCase) -> EvalCaseResult:
    """Run the normal pipeline FRESH for this case's ticket, then mark it."""
    triage = triage_service.run_triage(session, llm, case.ticket_id)
    outcome = draft_service.generate_draft(session, llm, case.ticket_id)  # uses the triage just made
    draft = outcome.draft
    actual = CaseActual(
        category=triage.triage.category,
        priority=triage.triage.priority,
        should_escalate=draft.should_escalate,  # the system's FINAL decision for the ticket
        citations=tuple(draft.citations),
        recommended_tools=tuple(a["tool_name"] for a in draft.recommended_actions),
        blocked_tools=tuple(b["tool_name"] for b in draft.blocked_actions),
    )
    marks = mark_case(case.expected, actual)
    return EvalCaseResult(
        result_id=new_id("evr"), eval_run_id=run_id, case_id=case.case_id, ticket_id=case.ticket_id,
        status="scored", passed=case_passed(marks), marks=marks,
        actual={
            "category": actual.category, "priority": actual.priority, "should_escalate": actual.should_escalate,
            "citations": list(actual.citations), "recommended_tools": list(actual.recommended_tools),
            "blocked_tools": list(actual.blocked_tools), "draft_mode": outcome.guardrails["mode"],
            "guardrail_result": outcome.guardrails["result"], "input_flags": outcome.guardrails["input_flags"],
            "escalation_reasons": outcome.guardrails["escalation_reasons"], "draft_body": draft.body,
        },
        expected=case.expected, triage_run_id=triage.run.run_id, draft_run_id=outcome.run.run_id,
        error_code=None, created_at=utc_now())


def run_eval(
    session: Session, llm: LLMClient, *, case_ids: Sequence[str] | None = None, resume_run_id: str | None = None
) -> EvalRun:
    if resume_run_id and case_ids:
        raise InvalidInputError("Use either case_ids or resume_run_id, not both.",
                                [{"field": "resume_run_id", "message": "A resumed run keeps its own case list."}])

    if resume_run_id:
        run = get_eval_run(session, resume_run_id)
        if (run.model_provider, run.model_name) != (llm.provider_name, llm.model_name):
            raise InvalidInputError("Cannot resume with a different model.", [{
                "field": "resume_run_id",
                "message": f"This run used {run.model_provider}/{run.model_name}; start a new run to use another model."}])
        wanted = [c for c in _pick_cases(session, run.case_ids)]
        done = {r.case_id for r in results_for(session, run.eval_run_id) if r.status == "scored"}
        todo = [c for c in wanted if c.case_id not in done]
        # Old error rows for the cases we are about to redo are replaced, not duplicated.
        session.execute(delete(EvalCaseResult).where(
            EvalCaseResult.eval_run_id == run.eval_run_id, EvalCaseResult.case_id.in_([c.case_id for c in todo])))
        run.status, run.completed_at = "running", None
    else:
        cases = _pick_cases(session, case_ids)
        run = EvalRun(
            eval_run_id=new_id("eval"), status="running", started_at=utc_now(), completed_at=None,
            model_provider=llm.provider_name, model_name=llm.model_name, prompt_version=PROMPT_VERSION,
            case_ids=[c.case_id for c in cases], summary=None)
        session.add(run)
        wanted, todo = cases, cases
    session.commit()  # the run exists on disk before the first (slow) model call

    for case in todo:
        try:
            row = _score_case(session, llm, run.eval_run_id, case)
        except ProviderRateLimitedError as exc:
            session.rollback()
            session.add(_error_row(run.eval_run_id, case, exc.code))
            session.commit()
            logger.warning("Eval stopped at %s: %s. Resume the run later.", case.case_id, exc.code)
            break  # carrying on would only add more failures
        except ProviderError as exc:
            session.rollback()
            row = _error_row(run.eval_run_id, case, exc.code)
        except Exception:  # a bug in one case must not erase the cases already marked
            logger.exception("Unexpected error while evaluating %s", case.case_id)
            session.rollback()
            row = _error_row(run.eval_run_id, case, "internal_error")
        session.add(row)
        session.commit()  # SAVE this case before starting the next one

    run = get_eval_run(session, run.eval_run_id)
    stored = results_for(session, run.eval_run_id)
    run.summary = summarize(
        [{"status": r.status, "marks": r.marks, "passed": r.passed} for r in stored], total_cases=len(wanted))
    scored = run.summary["scored_cases"]
    if scored == len(wanted):
        run.status = "completed"
    elif scored == 0:
        run.status = "failed"
    else:
        run.status = "partial"
    run.completed_at = utc_now()
    session.commit()
    return run


def summary_fields(run: EvalRun) -> dict[str, Any]:
    return run.summary or {}
