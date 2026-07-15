# Content Assistant Agent

This project implements a routed multi-agent content workflow:

1. `IdeaAgent` turns a topic into several safe blog angles.
2. `WriterAgent` expands approved ideas into a technical draft.
3. `FormatterAgent` edits the draft into clean Markdown.

The implementation lives in `agent.py` and still exposes `root_agent` for Google ADK.

## Evaluation-Focused Enhancements

- Tool contracts: every tool has an explicit JSON-schema contract, parameter validation, return contract, examples, and guided validation errors.
- Context and memory: session state is persisted in `.agent_sessions/`, old turns are compacted into a summary, and async load/save operations keep the workflow usable in server contexts.
- Personas and constraints: each sub-agent has a clear persona plus shared domain constraints for safe educational content.
- Orchestration and routing: workflow steps route by intent across configurable models instead of hard-coding one model everywhere.
- Guardrails and human review: high-risk topics, personal data, and secret-like inputs are detected before model calls; review requests are durably queued.
- Observability: tool and workflow events are written as structured JSONL traces in `logs/agent_events.jsonl` with PII redaction and intent/outcome capture.
- CI and evals: offline tests and architecture evals validate the key contracts without requiring a Gemini API key.
- Secret handling: `.env` is supported for local development, while `infra/terraform` documents Google Secret Manager injection for deployed environments.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `GOOGLE_API_KEY` in `.env` for local model calls. Do not commit `.env`.

## Run Locally

```python
from agent import run_content_workflow_sync

result = run_content_workflow_sync("observability for AI agents")
print(result.formatted)
```

Optional routing variables:

- `IDEA_MODEL`, default `gemini-2.0-flash`
- `WRITER_MODEL`, default `gemini-1.5-pro`
- `FORMATTER_MODEL`, default `gemini-2.0-flash`
- `SAFETY_MODEL`, default `gemini-1.5-flash`

## Test and Evaluate

```bash
python3 -m unittest discover -s tests
python3 scripts/run_evals.py
```

The eval runner checks JSON tool schemas, memory compaction, strategic model routing, guardrails, human-review hooks, and PII-safe observability.

## Runtime Files

Runtime state is intentionally excluded from git:

- `.agent_sessions/*.json` stores persistent session state.
- `.agent_sessions/human_review_requests.jsonl` stores pending review hooks.
- `logs/agent_events.jsonl` stores structured traces.

## Infrastructure

`infra/terraform/main.tf` defines a minimal Google Secret Manager setup for storing `GOOGLE_API_KEY` outside source code. In production, mount the secret as an environment variable for the app runtime instead of using a checked-in file.
