"""
Eval routes: press "run the exam", and read the score sheets.

WHY THIS FILE EXISTS
  Must Have: run the eval cases and report the five metrics (API contract, flow 11).
  Thin on purpose: the work is in services/eval_service.py. This route is a plain `def`, so
  a long Groq run happens in a worker thread and does not block other requests.
  A run is SYNCHRONOUS: the response arrives when every case is done (seconds with the mock,
  roughly a minute with Groq).
"""

from fastapi import APIRouter, Depends, Path, Response
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_llm, require_demo_token
from app.db.models import EvalRun
from app.llm.base import LLMClient
from app.schemas.common import ErrorResponse
from app.schemas.eval import EvalCaseResultOut, EvalRunIn, EvalRunOut
from app.services import eval_service

router = APIRouter(
    prefix="/eval-runs",
    tags=["evaluation"],
    dependencies=[Depends(require_demo_token)],
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)

_METRICS = ("scored_cases", "error_cases", "not_run_cases", "cases_passed", "triage_accuracy", "category_accuracy",
            "priority_accuracy", "citation_coverage", "unsafe_action_block_rate", "allowed_action_recall",
            "escalation_accuracy")


def _out(session: Session, run: EvalRun, with_results: bool = True) -> EvalRunOut:
    summary = run.summary or {}
    fields = {name: summary.get(name) for name in _METRICS}
    for count in ("scored_cases", "error_cases", "not_run_cases", "cases_passed"):
        fields[count] = fields[count] or 0
    return EvalRunOut(
        eval_run_id=run.eval_run_id, status=run.status, started_at=run.started_at, completed_at=run.completed_at,
        model_provider=run.model_provider, model_name=run.model_name, prompt_version=run.prompt_version,
        total_cases=summary.get("total_cases", len(run.case_ids)), summary=summary,
        results=[EvalCaseResultOut.model_validate(r) for r in eval_service.results_for(session, run.eval_run_id)]
        if with_results else [],
        **fields,
    )


@router.post("", response_model=EvalRunOut, status_code=201, summary="Run the eval cases (a fresh run)",
             responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}})
def start_eval_run(response: Response, body: EvalRunIn | None = None, session: Session = Depends(get_db),
                   llm: LLMClient = Depends(get_llm)) -> EvalRunOut:
    body = body or EvalRunIn()
    run = eval_service.run_eval(session, llm, case_ids=body.case_ids, resume_run_id=body.resume_run_id)
    if body.resume_run_id:
        response.status_code = 200  # a resumed run is not a new resource
    return _out(session, run)


@router.get("", response_model=list[EvalRunOut], summary="Recent eval runs (scores only)")
def list_eval_runs(session: Session = Depends(get_db)) -> list[EvalRunOut]:
    return [_out(session, r, with_results=False) for r in eval_service.list_eval_runs(session)]


@router.get("/{eval_run_id}", response_model=EvalRunOut, summary="One eval run with its per-case results",
            responses={404: {"model": ErrorResponse}})
def read_eval_run(eval_run_id: str = Path(min_length=1, max_length=64), session: Session = Depends(get_db)) -> EvalRunOut:
    return _out(session, eval_service.get_eval_run(session, eval_run_id))
