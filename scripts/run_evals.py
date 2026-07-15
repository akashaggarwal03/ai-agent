"""Offline architecture evals for the content assistant."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent


def check_tool_json_schemas() -> tuple[bool, str]:
    for contract in agent.TOOL_CONTRACTS.values():
        params = contract.parameters
        if params.get("type") != "object":
            return False, f"{contract.name} parameters must be an object schema"
        if "required" not in params or "properties" not in params:
            return False, f"{contract.name} schema lacks required/properties"
        if params.get("additionalProperties") is not False:
            return False, f"{contract.name} must reject extra properties"
    return True, "tool schemas are explicit"


async def check_context_memory() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        store = agent.SessionMemoryStore(Path(tmp), max_turns=1)
        await store.append_turn("eval", "user", "one")
        await store.append_turn("eval", "assistant", "two")
        state = await store.load("eval")
        if len(state.turns) != 1 or "one" not in state.compacted_summary:
            return False, "memory did not compact old turns"
    return True, "memory persists and compacts"


def check_model_routing() -> tuple[bool, str]:
    models = {route["model"] for route in agent.MODEL_ROUTES.values()}
    if len(models) < 2:
        return False, "all routes use the same model"
    return True, f"configured models: {sorted(models)}"


def check_guardrails_and_review() -> tuple[bool, str]:
    review_required, reason = agent.needs_human_review("malware credential theft")
    if not review_required or not reason:
        return False, "high-risk topic did not trigger review"
    try:
        agent.check_guardrails("api_key=abc123")
    except agent.GuardrailViolation:
        return True, "guardrails catch secrets and high-risk review exists"
    return False, "secret-like input was not rejected"


def check_observability() -> tuple[bool, str]:
    redacted = agent.redact_pii("user@example.com token=abc")
    if "user@example.com" in redacted or "abc" in redacted:
        return False, "PII redaction failed"
    return True, "trace redaction is active"


async def main() -> int:
    checks = {
        "tool-json-schemas": check_tool_json_schemas(),
        "context-memory": await check_context_memory(),
        "model-routing": check_model_routing(),
        "guardrails-human-review": check_guardrails_and_review(),
        "observability": check_observability(),
    }
    report = {
        "name": "content-workflow-contract-eval",
        "passed": all(ok for ok, _ in checks.values()),
        "results": {
            name: {"passed": ok, "detail": detail}
            for name, (ok, detail) in checks.items()
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
