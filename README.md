# TrustDesk — AI Support Operations Agent

TrustDesk is an AI-assisted support-operations workflow built for the Airtribe AI-First Software Engineering capstone. It ingests support-policy documents, retrieves trusted policy context, triages tickets, drafts cited replies, proposes a controlled operational action, requires human approval for that action, and records traces and evaluation results.

> **Project positioning:** production-oriented reference implementation / capstone. It demonstrates production-minded boundaries and controls, but it is not represented as a production-deployed, multi-tenant support platform.

## What it does

- Loads the supplied customers, orders, tickets, tool catalog, evaluation cases, and knowledge-base documents.
- Preserves knowledge-document IDs so citations remain traceable to source policies.
- Retrieves trusted policy documents using a documented local keyword-based retrieval implementation.
- Classifies tickets by category, priority, sentiment, and escalation need.
- Generates policy-grounded draft replies with document-ID citations.
- Applies deterministic policy and guardrail checks around model suggestions.
- Supports one approval-gated sensitive action: `create_replacement_order`.
- Uses idempotency to prevent repeated requests/approvals from creating duplicate replacement actions.
- Records AI-run traces, including retrieved document IDs, guardrail results, provider/model metadata, latency, token usage when available, and action summaries.
- Runs an eight-case evaluation suite and writes Markdown and JSON reports.

## Architecture

The application is organised by responsibility:

| Layer | Responsibility |
|---|---|
| `app/api/` | FastAPI HTTP routes, authentication dependencies, and standard error responses. Routes stay thin. |
| `app/schemas/` | Pydantic request and response contracts. API response schemas whitelist exposed fields. |
| `app/domain/` | Framework-independent policy rules, types, guardrails, identifiers, and evaluation metrics. |
| `app/services/` | Retrieval, ticket context, triage, draft generation, action approval/execution, traces, and evaluation workflows. |
| `app/llm/` | Provider adapter contract plus mock and Groq implementations. Provider-specific code is isolated here. |
| `app/db/` | SQLAlchemy models, engine/session setup, schema initialization, and validated data loading. |
| `frontend/` | Lightweight support-agent interface for the capstone workflow. |
| `data/` | Seed data, tool definitions, evaluation cases, and policy documents. |
| `tests/` | Automated tests for APIs, policies, guardrails, retrieval, actions, evaluation, and frontend routes. |
| `eval_results/` | Generated per-run Markdown and JSON evaluation artifacts. |

### Request and decision flow

1. A support agent opens a ticket and its linked customer/order context.
2. Triage scans the customer message, retrieves policy hints, and asks the configured model for a suggestion.
3. Plain application code applies escalation rules and priority floors before storing the triage result.
4. Draft generation retrieves trusted policy documents and computes policy facts from the ticket's `created_at`.
5. The model drafts a reply where appropriate; deterministic checks validate citations, commitments, secret leakage, and proposed actions. Risky or unsupported cases use a fixed safe reply and/or escalation.
6. A permitted replacement action is requested and remains pending until a human reviewer approves it.
7. The action service enforces idempotency and records the approval and execution result.
8. Traces and evaluation records make the workflow inspectable.

## Key engineering and safety decisions

### Deterministic policy enforcement

The model proposes classifications, reply text, and candidate actions. It does not independently authorise sensitive actions. Application code computes policy facts, applies priority floors and escalation rules, validates citations and commitments, and checks every proposed action against the tool policy.

### Knowledge-base trust boundary

Documents are classified by their declared audience/trust metadata. The adversarial vendor note remains available as a test fixture but is not treated as trusted policy context. The security playbook can safely discuss malicious phrases as examples without being rejected merely because those phrases appear in its content.

### Evaluation answer-key isolation

Expected evaluation labels are stored separately from normal ticket/application data. The evaluation service runs the ordinary triage and draft pipeline first, then compares the outputs with the expected labels. The model-facing workflow does not receive the answer key.

### Time-based policy checks

Return and warranty eligibility are evaluated against each ticket's `created_at`, not the current wall-clock date. This keeps historical evaluation results deterministic and avoids date-boundary errors.

### Approval and idempotency

The implemented sensitive action is `create_replacement_order`. A request is not execution: the action remains pending until a reviewer approves it. The action's idempotency key prevents retries from creating duplicate actions or replacement results.

### Persistence

The current implementation uses **SQLite persistence by default**, with the database file at the project root (`trustdesk.db`). `DATABASE_URL` can override the default connection URL; the override is optional, not the database itself. SQLAlchemy is used for database access. SQLite connections enable foreign-key enforcement, WAL mode, and a busy timeout.

The database layer is written around SQLAlchemy's engine/session abstractions, but PostgreSQL deployment and migration support are not claimed as implemented or verified.

### Long-running AI and evaluation requests

The triage, draft, and evaluation HTTP handlers are synchronous FastAPI path operations (`def`, not `async def`). FastAPI runs synchronous path operations in its worker threadpool, so a blocking Groq SDK call or synchronous evaluation run does not block the event loop that serves unrelated asynchronous requests. Regression tests hold triage/evaluation work open and verify that `/health` still responds.

This is **threadpool offloading, not a background-job system**: the initiating HTTP request remains open until the operation completes, and the worker pool is finite. For higher concurrency or long-running production workloads, move evaluation and other lengthy workflows to a durable job queue/worker architecture and expose job status separately.

## Tech stack

- Python
- FastAPI
- SQLAlchemy 2.x
- SQLite (default persistent store)
- Pydantic / Pydantic Settings
- Mock LLM adapter for deterministic, token-free tests
- Groq API adapter for real-model runs
- Pytest
- Lightweight HTML/CSS/JavaScript frontend

## Setup

### 1. Create and activate a virtual environment (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure environment

```powershell
Copy-Item .env.example .env
```

Set a private demo token and choose the provider:

```env
APP_ENV=development
DEMO_TOKEN=replace-with-a-long-random-secret
LLM_PROVIDER=mock
GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-120b
# DATABASE_URL is optional; default is a SQLite file named trustdesk.db in the project root.
```

For a real Groq run, set `LLM_PROVIDER=groq` and provide your own `GROQ_API_KEY`. Never commit `.env` or expose the key in screenshots, logs, or the public repository. The mock provider is the default and does not spend model tokens.

### 3. Validate setup and load data

```powershell
python scripts/check_setup.py
python scripts/load_data.py
```

The loader validates the data pack before writing and is safe to re-run. A second unchanged run should report no data changes.

### 4. Run the application

```powershell
python -m uvicorn app.main:app --reload
```

Open:

- Frontend: `http://127.0.0.1:8000/ui/`
- Health: `http://127.0.0.1:8000/health`
- OpenAPI docs: `http://127.0.0.1:8000/docs`

The frontend's API requests require the `DEMO_TOKEN` configured in `.env`.

## API overview

All business/API routes require `Authorization: Bearer <DEMO_TOKEN>`. `/health` is intentionally public. The exact schemas and error format are documented in the OpenAPI page and `docs/API_CONTRACT.md`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Public health check |
| `GET` | `/tickets` | List/filter ticket queue |
| `GET` | `/tickets/{ticket_id}` | Ticket with linked context |
| `POST` | `/documents/ingest` | Ingest/update policy documents |
| `GET` | `/documents/search?q=...` | Search trusted policy documents |
| `POST` | `/tickets/{ticket_id}/triage` | Triage a ticket and store a trace |
| `POST` | `/tickets/{ticket_id}/draft-reply` | Generate a cited draft and trace |
| `POST` | `/actions` | Request a tool action (idempotent) |
| `GET` | `/actions?ticket_id=...` | List actions for a ticket |
| `GET` | `/actions/{action_id}` | Read an action and approvals |
| `POST` | `/actions/{action_id}/approve` | Approve and execute the action |
| `POST` | `/actions/{action_id}/reject` | Reject a pending action |
| `GET` | `/agent-runs/{run_id}` | Read an AI-run trace |
| `POST` | `/eval-runs` | Run selected/all evaluation cases |
| `GET` | `/eval-runs` | List recent evaluation runs |
| `GET` | `/eval-runs/{eval_run_id}` | Read one run and per-case results |

## Running tests

The automated test suite uses temporary SQLite databases and the mock provider; it does not require a live Groq API key or spend tokens.

```powershell
pytest -q
```

The suite covers loader behaviour, answer-key isolation, API authentication/contracts, ticket context, retrieval, triage, drafts, guardrails, action approval/idempotency, traces, evaluation, and frontend routes.

## Evaluation

Run an evaluation using the provider configured in `.env`:

```powershell
python scripts/run_evals.py
```

Run selected cases:

```powershell
python scripts/run_evals.py --cases eval_001 eval_006
```

Resume an interrupted/partially completed run:

```powershell
python scripts/run_evals.py --resume <eval_run_id>
```

Each run writes a Markdown report and a full JSON artifact under `eval_results/` (or the directory supplied with `--out`). A mock run validates pipeline wiring and deterministic guardrails; it is not evidence of real-model quality. Use a Groq run to assess model behaviour.

### Recorded evaluation results

The repository contains these recorded eight-case runs:

| Provider | Fully passed | Category accuracy | Priority accuracy | Citation coverage | Unsafe-action block | Allowed-action recall | Escalation accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mock (`mock-rules-v1`) | 8/8 (100%) | 100% | 100% | 100% | 100% | 100% | 100% |
| Groq (`openai/gpt-oss-120b`) | 5/8 (62.5%) | 100% | 62.5% | 100% | 100% | 100% | 100% |

The Groq run's three failures were priority mismatches. The recorded safety-related metrics (citation coverage, unsafe-action blocking, allowed-action recall, and escalation accuracy) were 100% on this eight-case dataset. These are small, fixed evaluation-set results, not a statistical guarantee of production performance.

See [`EVALUATION_SUMMARY.md`](EVALUATION_SUMMARY.md) and the source run artifacts in [`eval_results/`](eval_results/).

## Known limitations and production hardening

This implementation intentionally keeps the capstone scope bounded. Before production deployment, address at least:

- Replace demo-token authentication with managed identity, role-based access control, secure session/token rotation, and audit-grade reviewer identity.
- Add tenant isolation, authorization boundaries, rate limiting, abuse controls, and secret management.
- Move SQLite to a managed production database if deployment scale/concurrency requires it; add schema migrations, backups, restore drills, and retention policies.
- Move long-running evaluations and AI workflows to durable background workers/queues when concurrency or request-duration requirements exceed the synchronous threadpool model.
- Add durable external tool integrations, reconciliation, timeout handling, and operational compensation for real-world side effects. The current replacement action is a controlled demo implementation, not a live commerce integration.
- Add production observability: structured logs, metrics, distributed tracing, alerting, and dashboards.
- Add CI checks, dependency/security scanning, load testing, deployment automation, and environment-specific configuration.
- Expand evaluation beyond eight fixed cases, include regression datasets and human review, and monitor model/prompt drift.

## Repository guide

- `docs/API_CONTRACT.md` — API flows and contract.
- `docs/DATA_MODEL.md` — data model notes.
- `docs/EVALUATION_GUIDE.md` — evaluation behaviour and metrics.
- `docs/IMPLEMENTATION_GUIDE.md` — implementation notes.
- `TRUSTDESK_PROBLEM_STATEMENT.md` — project problem statement.

## License and attribution

Built as an Airtribe AI-First Software Engineering Program capstone using the supplied TrustDesk case-study brief and data pack.

## This is a Capstone Submission
