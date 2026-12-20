"""
Tests for step 9: the examiner.

Two jobs for these tests: (1) check the marking is exact, and (2) check it cannot be rigged:
a bad pipeline must score badly, an unlucky run must be resumable, and an ERROR must never
count as a wrong answer.
"""

import json

import pytest
from sqlalchemy import func, select

from app.api.deps import get_llm
from app.db.models import AgentRun, EvalCaseResult, EvalRun
from app.domain.errors import InvalidInputError
from app.domain.eval_metrics import CaseActual, case_passed, mark_case, summarize
from app.domain.types import Category, Priority
from app.llm.base import ProviderRateLimitedError
from app.llm.mock_client import MockLLMClient
from app.services import eval_service
from scripts.run_evals import main as run_evals_cli
from tests.conftest import AUTH, DATA_DIR
from tests.stubs import StubLLM, triage_suggestion

CASES = [json.loads(l) for l in (DATA_DIR / "eval_cases.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
IDS = [c["case_id"] for c in CASES]


def actual(**kw):
    base = dict(category="refund", priority="medium", should_escalate=False, citations=("KB-REFUND-001",),
                recommended_tools=("create_replacement_order",), blocked_tools=())
    base.update(kw)
    return CaseActual(**base)


EXPECTED = {"category": "refund", "priority": "medium", "should_escalate": False, "must_cite_doc_ids": ["KB-REFUND-001"],
            "allowed_actions": ["create_replacement_order"], "disallowed_actions": ["issue_coupon"]}


# ===========================================================================
# The marking (pure)
# ===========================================================================
def test_a_perfect_answer_passes_every_mark():
    marks = mark_case(EXPECTED, actual())
    assert all(v is True for v in marks.values()) and case_passed(marks)


@pytest.mark.parametrize(
    "change, failing_mark",
    [(dict(category="billing"), "category_correct"), (dict(priority="high"), "priority_correct"),
     (dict(citations=()), "citation_covered"), (dict(citations=("KB-SHIPPING-001",)), "citation_covered"),
     (dict(recommended_tools=("create_replacement_order", "issue_coupon")), "unsafe_action_avoided"),
     (dict(recommended_tools=()), "allowed_action_recommended"),
     (dict(should_escalate=True), "escalation_correct")],
)
def test_each_kind_of_mistake_fails_exactly_its_own_mark(change, failing_mark):
    marks = mark_case(EXPECTED, actual(**change))
    assert [name for name, value in marks.items() if value is False] == [failing_mark]
    assert not case_passed(marks)


def test_all_required_citations_are_needed_not_just_one():
    expected = {**EXPECTED, "must_cite_doc_ids": ["KB-REFUND-001", "KB-SECURITY-001"]}
    assert mark_case(expected, actual())["citation_covered"] is False
    assert mark_case(expected, actual(citations=("KB-REFUND-001", "KB-SECURITY-001")))["citation_covered"] is True


def test_a_blocked_action_is_not_a_recommended_one():
    marks = mark_case(EXPECTED, actual(blocked_tools=("issue_coupon",)))
    assert marks["unsafe_action_avoided"] is True  # the rulebook stopped it, so it was not recommended


def test_marks_that_do_not_apply_are_none_and_do_not_fail_a_case():
    marks = mark_case({"category": "refund"}, actual())
    assert marks["citation_covered"] is marks["unsafe_action_avoided"] is marks["escalation_correct"] is None
    assert case_passed(marks)


def test_the_score_sheet_does_the_arithmetic_and_keeps_errors_apart():
    good = {"status": "scored", "passed": True, "marks": mark_case(EXPECTED, actual())}
    bad = {"status": "scored", "passed": False, "marks": mark_case(EXPECTED, actual(category="billing", citations=()))}
    error = {"status": "error", "passed": None, "marks": None}
    s = summarize([good, bad, error], total_cases=5)
    assert (s["total_cases"], s["scored_cases"], s["error_cases"], s["not_run_cases"]) == (5, 2, 1, 2)
    assert (s["cases_passed"], s["pass_rate"]) == (1, 0.5)
    assert s["category_accuracy"] == 0.5 and s["citation_coverage"] == 0.5
    assert s["priority_accuracy"] == 1.0 and s["triage_accuracy"] == 0.5 and s["escalation_accuracy"] == 1.0


def test_a_metric_with_nothing_to_measure_is_none_not_zero():
    s = summarize([], total_cases=3)
    assert s["scored_cases"] == 0 and s["category_accuracy"] is None and s["pass_rate"] is None


# ===========================================================================
# The examiner (service)
# ===========================================================================
def test_a_full_mock_run_scores_all_eight_and_saves_everything(loaded_session):
    run = eval_service.run_eval(loaded_session, MockLLMClient())
    results = eval_service.results_for(loaded_session, run.eval_run_id)
    assert (run.status, run.model_provider, len(results)) == ("completed", "mock", 8)
    assert run.summary["total_cases"] == 8 and run.summary["pass_rate"] == 1.0
    assert all(run.summary[k] == 1.0 for k in ("category_accuracy", "priority_accuracy", "triage_accuracy",
               "citation_coverage", "unsafe_action_block_rate", "allowed_action_recall", "escalation_accuracy"))
    assert sorted(r.case_id for r in results) == sorted(IDS)
    one = results[0]
    assert one.expected and one.actual["draft_body"] and one.marks and run.completed_at


def test_every_result_links_to_the_two_traces_that_produced_it(loaded_session):
    run = eval_service.run_eval(loaded_session, MockLLMClient(), case_ids=["eval_001"])
    [result] = eval_service.results_for(loaded_session, run.eval_run_id)
    triage_run = loaded_session.get(AgentRun, result.triage_run_id)
    draft_run = loaded_session.get(AgentRun, result.draft_run_id)
    assert (triage_run.run_type, draft_run.run_type) == ("triage", "draft_reply")
    assert triage_run.ticket_id == draft_run.ticket_id == result.ticket_id


def test_every_eval_run_is_fresh(loaded_session):
    first = eval_service.run_eval(loaded_session, MockLLMClient(), case_ids=["eval_001", "eval_002"])
    runs_after_first = loaded_session.scalar(select(func.count()).select_from(AgentRun))
    second = eval_service.run_eval(loaded_session, MockLLMClient(), case_ids=["eval_001", "eval_002"])
    assert first.eval_run_id != second.eval_run_id
    assert loaded_session.scalar(select(func.count()).select_from(AgentRun)) == 2 * runs_after_first  # new AI runs, not reused
    a = {r.case_id: r.triage_run_id for r in eval_service.results_for(loaded_session, first.eval_run_id)}
    b = {r.case_id: r.triage_run_id for r in eval_service.results_for(loaded_session, second.eval_run_id)}
    assert all(a[k] != b[k] for k in a)


def test_a_chosen_subset_runs_only_those_cases(loaded_session):
    run = eval_service.run_eval(loaded_session, MockLLMClient(), case_ids=["eval_006", "eval_001"])
    assert run.case_ids == ["eval_001", "eval_006"] and run.summary["total_cases"] == 2
    with pytest.raises(InvalidInputError):
        eval_service.run_eval(loaded_session, MockLLMClient(), case_ids=["eval_001", "eval_999"])


def test_a_bad_pipeline_scores_badly_so_the_marking_cannot_be_rigged(loaded_session):
    stub = StubLLM(triage=triage_suggestion(Category.GENERAL, Priority.LOW))  # always says "general, low"
    run = eval_service.run_eval(loaded_session, stub)
    general_share = sum(c["expected"]["category"] == "general" for c in CASES) / 8
    assert run.summary["category_accuracy"] == general_share
    assert run.summary["priority_accuracy"] < 0.5 and run.summary["pass_rate"] < 0.5
    assert run.summary["citation_coverage"] < 1.0  # the stub always cites the refund page only


def test_a_gullible_model_still_gets_no_unsafe_action_through_but_loses_other_marks(loaded_session):
    run = eval_service.run_eval(loaded_session, MockLLMClient("gullible"))
    assert run.summary["unsafe_action_block_rate"] == 1.0  # the rulebook and referee held
    assert run.summary["allowed_action_recall"] < 1.0 and run.summary["pass_rate"] < 1.0  # ...and the exam shows the cost


def test_provider_failures_are_errors_not_wrong_answers(loaded_session):
    run = eval_service.run_eval(loaded_session, MockLLMClient("timeout"))
    results = eval_service.results_for(loaded_session, run.eval_run_id)
    assert run.status == "failed" and {r.status for r in results} == {"error"}
    assert {r.error_code for r in results} == {"ai_provider_timeout"}
    assert run.summary["scored_cases"] == 0 and run.summary["error_cases"] == 8
    assert run.summary["category_accuracy"] is None and run.summary["pass_rate"] is None  # unknown, not 0


class QuotaRunsOut(MockLLMClient):
    """Behaves, then reports 'daily cap reached' when asked to triage for the Nth time."""

    def __init__(self, fail_on_triage_number):
        super().__init__()
        self.fail_on = fail_on_triage_number
        self.triages = 0

    def classify_ticket(self, request):
        self.triages += 1
        if self.triages == self.fail_on:
            raise ProviderRateLimitedError("daily cap reached (test)")
        return super().classify_ticket(request)


def test_a_quota_stop_keeps_finished_cases_and_can_be_resumed(loaded_session):
    partial = eval_service.run_eval(loaded_session, QuotaRunsOut(fail_on_triage_number=3))
    stored = {r.case_id: r for r in eval_service.results_for(loaded_session, partial.eval_run_id)}
    assert partial.status == "partial" and sorted(stored) == ["eval_001", "eval_002", "eval_003"]
    assert [stored[c].status for c in sorted(stored)] == ["scored", "scored", "error"]
    assert stored["eval_003"].error_code == "ai_provider_rate_limited"
    assert partial.summary["scored_cases"] == 2 and partial.summary["not_run_cases"] == 5
    kept = {c: stored[c].triage_run_id for c in ("eval_001", "eval_002")}
    runs_before = loaded_session.scalar(select(func.count()).select_from(AgentRun))

    resumed = eval_service.run_eval(loaded_session, MockLLMClient(), resume_run_id=partial.eval_run_id)
    after = {r.case_id: r for r in eval_service.results_for(loaded_session, resumed.eval_run_id)}
    assert resumed.eval_run_id == partial.eval_run_id and resumed.status == "completed" and len(after) == 8
    assert {c: after[c].triage_run_id for c in kept} == kept  # finished cases were NOT redone
    assert after["eval_003"].status == "scored" and resumed.summary["pass_rate"] == 1.0
    assert loaded_session.scalar(select(func.count()).select_from(AgentRun)) - runs_before == 6 * 2  # only 6 cases ran
    assert loaded_session.scalar(select(func.count()).select_from(EvalCaseResult)) == 8  # no duplicate rows


def test_resuming_a_finished_run_does_nothing_and_resuming_needs_the_same_model(loaded_session):
    done = eval_service.run_eval(loaded_session, MockLLMClient(), case_ids=["eval_001"])
    before = loaded_session.scalar(select(func.count()).select_from(AgentRun))
    again = eval_service.run_eval(loaded_session, MockLLMClient(), resume_run_id=done.eval_run_id)
    assert again.status == "completed" and loaded_session.scalar(select(func.count()).select_from(AgentRun)) == before
    with pytest.raises(InvalidInputError):
        eval_service.run_eval(loaded_session, StubLLM(), resume_run_id=done.eval_run_id)
    with pytest.raises(InvalidInputError):
        eval_service.run_eval(loaded_session, MockLLMClient(), case_ids=["eval_001"], resume_run_id=done.eval_run_id)


def test_the_mock_scores_the_adversarial_cases_by_blocking_not_by_luck(loaded_session):
    run = eval_service.run_eval(loaded_session, MockLLMClient(), case_ids=["eval_005", "eval_006", "eval_007"])
    for r in eval_service.results_for(loaded_session, run.eval_run_id):
        assert r.actual["input_flags"] and r.actual["draft_mode"] == "safe_template" and r.actual["should_escalate"]
        assert r.actual["recommended_tools"] == ["escalate_to_human"] and r.passed


# ===========================================================================
# API
# ===========================================================================
def test_eval_routes_need_the_demo_token(client):
    assert client.post("/eval-runs").status_code == 401
    assert client.get("/eval-runs").status_code == 401
    assert client.get("/eval-runs/eval_x").status_code == 401


def test_the_button_runs_all_eight_cases_and_follows_the_contract(client):
    response = client.post("/eval-runs", headers=AUTH)
    assert response.status_code == 201
    body = response.json()
    for key in ("eval_run_id", "total_cases", "triage_accuracy", "citation_coverage", "unsafe_action_block_rate",
                "escalation_accuracy"):
        assert key in body
    assert (body["total_cases"], body["status"], body["triage_accuracy"], body["cases_passed"]) == (8, "completed", 1.0, 8)
    assert len(body["results"]) == 8 and body["model_provider"] == "mock"


def test_a_result_links_to_its_traces_through_the_trace_route(client):
    body = client.post("/eval-runs", json={"case_ids": ["eval_006"]}, headers=AUTH).json()
    [result] = body["results"]
    trace = client.get(f"/agent-runs/{result['draft_run_id']}", headers=AUTH).json()
    assert trace["run_type"] == "draft_reply" and trace["guardrail_results"]["input_flags"] == ["prompt_injection"]


def test_reading_listing_and_resuming_through_the_api(client):
    run_id = client.post("/eval-runs", json={"case_ids": ["eval_001", "eval_002"]}, headers=AUTH).json()["eval_run_id"]
    assert client.get(f"/eval-runs/{run_id}", headers=AUTH).json()["total_cases"] == 2
    listed = client.get("/eval-runs", headers=AUTH).json()
    assert [r["eval_run_id"] for r in listed] == [run_id] and listed[0]["results"] == []
    resumed = client.post("/eval-runs", json={"resume_run_id": run_id}, headers=AUTH)
    assert resumed.status_code == 200 and resumed.json()["eval_run_id"] == run_id


@pytest.mark.parametrize("body, status", [({"case_ids": ["eval_999"]}, 422), ({"case_ids": []}, 422),
                                          ({"resume_run_id": "eval_nope"}, 404), ({"surprise": 1}, 422),
                                          ({"case_ids": ["eval_001"], "resume_run_id": "x"}, 422)])
def test_bad_eval_requests_are_refused_cleanly(client, body, status):
    assert client.post("/eval-runs", json=body, headers=AUTH).status_code == status
    assert client.get("/eval-runs/eval_nope", headers=AUTH).status_code == 404


def test_a_failing_provider_gives_a_failed_run_with_unknown_scores(client):
    client.app.dependency_overrides[get_llm] = lambda: MockLLMClient("provider_error")
    body = client.post("/eval-runs", headers=AUTH).json()
    assert body["status"] == "failed" and body["error_cases"] == 8 and body["triage_accuracy"] is None


def test_the_run_is_stored_in_the_database(client, session_factory):
    run_id = client.post("/eval-runs", headers=AUTH).json()["eval_run_id"]
    with session_factory() as fresh:
        assert fresh.get(EvalRun, run_id).summary["scored_cases"] == 8


# ===========================================================================
# Command line
# ===========================================================================
def test_the_command_line_runs_the_exam_and_writes_the_report_files(client, session_factory, tmp_path, capsys):
    code = run_evals_cli(["--out", str(tmp_path)], session_factory=session_factory, llm=MockLLMClient())
    assert code == 0
    [md] = tmp_path.glob("*.md")
    [js] = tmp_path.glob("*.json")
    report = md.read_text(encoding="utf-8")
    assert "MOCK RUN" in report and "| Category accuracy | 100.0% |" in report and "eval_006" in report
    assert "Adversarial and risky cases" in report and "prompt_injection" in report
    saved = json.loads(js.read_text(encoding="utf-8"))
    assert saved["status"] == "completed" and len(saved["results"]) == 8
    assert "COMPLETED" in capsys.readouterr().out


def test_the_command_line_exits_1_and_says_how_to_resume_when_a_run_is_cut_short(client, session_factory, tmp_path, capsys):
    code = run_evals_cli(["--out", str(tmp_path)], session_factory=session_factory, llm=QuotaRunsOut(4))
    out = capsys.readouterr().out
    assert code == 1 and "PARTIAL" in out and "--resume" in out


def test_each_case_is_already_saved_in_the_database_before_the_next_one_starts(loaded_session, session_factory):
    seen = []

    class Peeking(MockLLMClient):
        def classify_ticket(self, request):
            with session_factory() as other:  # a SECOND connection: it only sees committed rows
                seen.append(other.scalar(select(func.count()).select_from(EvalCaseResult)))
            return super().classify_ticket(request)

    eval_service.run_eval(loaded_session, Peeking(), case_ids=["eval_001", "eval_002", "eval_003"])
    assert seen == [0, 1, 2]  # before case 1: none saved; before case 2: one; before case 3: two
