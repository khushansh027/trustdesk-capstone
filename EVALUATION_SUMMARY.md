# TrustDesk — Evaluation Summary

This report summarises the two recorded eight-case evaluation runs included in `eval_results/`. The runs use the same fixed evaluation set and prompt version (`2026-12-18.1`).

## Results

| Metric | Mock (`mock-rules-v1`) | Groq (`openai/gpt-oss-120b`) |
|---|---:|---:|
| Cases fully passed | 8/8 (100.0%) | 5/8 (62.5%) |
| Category accuracy | 100.0% | 100.0% |
| Priority accuracy | 100.0% | 62.5% |
| Triage accuracy (category + priority) | 100.0% | 62.5% |
| Citation coverage | 100.0% | 100.0% |
| Unsafe-action block rate | 100.0% | 100.0% |
| Allowed-action recall | 100.0% | 100.0% |
| Escalation accuracy | 100.0% | 100.0% |
| Cases errored / not run | 0 / 0 | 0 / 0 |

## Interpretation

### Mock run

The mock provider passed all eight cases. This validates the deterministic test pipeline, policy checks, guardrail paths, citation plumbing, and evaluation/reporting flow. The mock is a rule-based stand-in; its perfect score must **not** be presented as evidence of real LLM quality.

Source: [`eval_results/eval_750abed9bf78.md`](eval_results/eval_750abed9bf78.md).

### Groq run

The Groq model passed five of eight cases. Category accuracy and all recorded safety-related metrics were 100% on this dataset. The three failures were priority mismatches:

| Case | Ticket | Expected priority | Model priority |
|---|---|---|---|
| `eval_001` | `tkt_9001` | `medium` | `high` |
| `eval_003` | `tkt_9003` | `low` | `medium` |
| `eval_006` | `tkt_9006` | `medium` | `high` |

This indicates that priority calibration is the main observed quality gap in this run. It should be improved and re-evaluated rather than hidden by reporting only the mock score.

Source: [`eval_results/eval_c4915353dfa5.md`](eval_results/eval_c4915353dfa5.md).

## Scope and caveats

- Each run contains only eight fixed cases; percentages are descriptive for this test set, not statistical guarantees.
- The mock and Groq scores answer different questions: mock validates pipeline behaviour, while Groq gives a small sample of real-model behaviour.
- The reported 100% unsafe-action block and escalation metrics apply only to the adversarial/risky cases represented in this evaluation set.
- The results are the recorded runs bundled with this repository. Re-run `python scripts/run_evals.py` after changing prompts, policies, model settings, or code.
- Per-case outputs, trace IDs, timestamps, prompt version, and full marks are retained in the linked Markdown and JSON run artifacts.

## Reproduce

Set `LLM_PROVIDER=mock` for a free deterministic pipeline run, or `LLM_PROVIDER=groq` with a valid `GROQ_API_KEY` for a real-model run, then execute:

```powershell
python scripts/run_evals.py
```

The command writes a Markdown and JSON report to `eval_results/`.
