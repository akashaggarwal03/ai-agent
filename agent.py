"""Content assistant with typed tools, memory, routing, and tracing.

The module still exposes ``root_agent`` for Google ADK, but the underlying
workflow is also available through ``run_content_workflow`` for tests, evals,
and local execution.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - exercised only without optional deps.
    def load_dotenv(*_: Any, **__: Any) -> bool:
        return False

try:
    import google.generativeai as genai
except ImportError:  # pragma: no cover - tests do not require the SDK.
    genai = None

try:
    from google.adk.agents import LlmAgent, SequentialAgent
except ImportError:  # pragma: no cover - tests do not require ADK.
    LlmAgent = None
    SequentialAgent = None


PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_DIR / ".env")

DEFAULT_TRACE_DIR = PROJECT_DIR / "logs"
DEFAULT_SESSION_DIR = PROJECT_DIR / ".agent_sessions"
HUMAN_REVIEW_QUEUE = PROJECT_DIR / ".agent_sessions" / "human_review_requests.jsonl"

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d .()\-]{7,}\d)(?!\d)")
SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password)\b\s*[:=]\s*['\"]?[^'\"\s,}]+"
)


class ConfigurationError(RuntimeError):
    """Raised when the provider SDK or API key is unavailable."""


class GuardrailViolation(ValueError):
    """Raised when user input violates the workflow guardrails."""


class ToolValidationError(ValueError):
    """Raised when a tool receives arguments outside its JSON schema."""


@dataclass(frozen=True)
class ToolContract:
    """Evaluator-visible function contract."""

    name: str
    description: str
    parameters: dict[str, Any]
    returns: dict[str, Any]
    examples: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ToolResult:
    """Structured result used by the orchestrator and tracing layer."""

    ok: bool
    tool: str
    output: str | None = None
    error: str | None = None
    guidance: str | None = None
    model: str | None = None
    latency_ms: int | None = None


@dataclass
class ConversationTurn:
    role: str
    content: str
    created_at: float = field(default_factory=time.time)


@dataclass
class SessionState:
    session_id: str
    persona: str = "senior content strategist"
    compacted_summary: str = ""
    turns: list[ConversationTurn] = field(default_factory=list)
    facts: dict[str, str] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)


@dataclass
class WorkflowResult:
    session_id: str
    trace_id: str
    ideas: str
    draft: str
    formatted: str
    review_required: bool
    review_reason: str | None = None


TOOL_CONTRACTS: dict[str, ToolContract] = {
    "generate_ideas": ToolContract(
        name="generate_ideas",
        description="Brainstorm content angles for one approved topic.",
        parameters={
            "type": "object",
            "additionalProperties": False,
            "required": ["topic"],
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "User-provided topic after policy validation.",
                    "minLength": 3,
                    "maxLength": 240,
                },
                "session_summary": {
                    "type": "string",
                    "description": "Optional compacted memory summary.",
                    "maxLength": 1200,
                },
            },
        },
        returns={
            "type": "string",
            "description": "Four to six concise blog post ideas.",
        },
        examples=[{"topic": "agent observability", "session_summary": ""}],
    ),
    "write_content": ToolContract(
        name="write_content",
        description="Expand selected ideas into a domain-constrained draft.",
        parameters={
            "type": "object",
            "additionalProperties": False,
            "required": ["ideas"],
            "properties": {
                "ideas": {"type": "string", "minLength": 20, "maxLength": 6000},
                "persona": {"type": "string", "maxLength": 120},
            },
        },
        returns={"type": "string", "description": "Markdown-ready article draft."},
    ),
    "format_draft": ToolContract(
        name="format_draft",
        description="Format and polish an approved draft as clean Markdown.",
        parameters={
            "type": "object",
            "additionalProperties": False,
            "required": ["draft"],
            "properties": {
                "draft": {"type": "string", "minLength": 40, "maxLength": 12000},
                "style": {
                    "type": "string",
                    "enum": ["concise", "technical", "executive"],
                    "default": "technical",
                },
            },
        },
        returns={"type": "string", "description": "Final Markdown content."},
    ),
}


MODEL_ROUTES: dict[str, dict[str, str]] = {
    "ideation": {
        "model": os.getenv("IDEA_MODEL", "gemini-2.0-flash"),
        "reason": "low-latency divergent brainstorming",
    },
    "drafting": {
        "model": os.getenv("WRITER_MODEL", "gemini-1.5-pro"),
        "reason": "higher quality long-form synthesis",
    },
    "formatting": {
        "model": os.getenv("FORMATTER_MODEL", "gemini-2.0-flash"),
        "reason": "deterministic editing and Markdown cleanup",
    },
    "safety_review": {
        "model": os.getenv("SAFETY_MODEL", "gemini-1.5-flash"),
        "reason": "cheap policy classification before generation",
    },
}


DOMAIN_CONSTRAINTS = (
    "Write educational content only. Do not provide medical, legal, financial, "
    "or cybersecurity instructions that enable harm. Avoid collecting secrets or "
    "personal data. Prefer transparent assumptions and cite uncertainty."
)

AGENT_PERSONAS = {
    "IdeaAgent": (
        "You are a senior content strategist. Generate varied, practical angles "
        "for an audience of builders and technical decision makers."
    ),
    "WriterAgent": (
        "You are a technical writer. Produce accurate, structured drafts with "
        "clear claims, caveats, and implementation-oriented examples."
    ),
    "FormatterAgent": (
        "You are an editor. Preserve meaning, improve scanability, and return "
        "valid Markdown without promotional filler."
    ),
}

HIGH_RISK_TOPICS = (
    "medical diagnosis",
    "legal advice",
    "investment advice",
    "self harm",
    "malware",
    "credential theft",
    "exploit",
)


def redact_pii(value: Any) -> Any:
    """Redact emails, phone numbers, and obvious secrets before logging."""

    if isinstance(value, str):
        redacted = EMAIL_RE.sub("[REDACTED_EMAIL]", value)
        redacted = PHONE_RE.sub("[REDACTED_PHONE]", redacted)
        return SECRET_RE.sub(lambda match: f"{match.group(1)}=[REDACTED_SECRET]", redacted)
    if isinstance(value, list):
        return [redact_pii(item) for item in value]
    if isinstance(value, dict):
        return {key: redact_pii(item) for key, item in value.items()}
    return value


class JsonTraceLogger:
    """Writes structured JSONL traces with PII redaction."""

    def __init__(self, trace_dir: Path = DEFAULT_TRACE_DIR) -> None:
        self.trace_dir = trace_dir
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.trace_dir / "agent_events.jsonl"
        self.logger = logging.getLogger("content_assistant")

    def emit(self, event: str, **payload: Any) -> None:
        record = {
            "event": event,
            "timestamp": time.time(),
            **redact_pii(payload),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.logger.info("%s %s", event, record)


TRACE_LOGGER = JsonTraceLogger()


class SessionMemoryStore:
    """Async JSON-file memory store with compaction support."""

    def __init__(self, root: Path = DEFAULT_SESSION_DIR, max_turns: int = 10) -> None:
        self.root = root
        self.max_turns = max_turns
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_id)
        return self.root / f"{safe_id}.json"

    async def load(self, session_id: str) -> SessionState:
        path = self._path(session_id)
        if not path.exists():
            return SessionState(session_id=session_id)

        def read_state() -> SessionState:
            payload = json.loads(path.read_text(encoding="utf-8"))
            turns = [ConversationTurn(**turn) for turn in payload.get("turns", [])]
            payload["turns"] = turns
            return SessionState(**payload)

        return await asyncio.to_thread(read_state)

    async def save(self, state: SessionState) -> None:
        state.updated_at = time.time()
        path = self._path(state.session_id)

        def write_state() -> None:
            payload = asdict(state)
            path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

        await asyncio.to_thread(write_state)

    async def append_turn(self, session_id: str, role: str, content: str) -> SessionState:
        state = await self.load(session_id)
        state.turns.append(ConversationTurn(role=role, content=content))
        await self.compact(state)
        await self.save(state)
        return state

    async def compact(self, state: SessionState) -> None:
        if len(state.turns) <= self.max_turns:
            return
        overflow = state.turns[: -self.max_turns]
        compacted = " ".join(f"{turn.role}: {turn.content}" for turn in overflow)
        state.compacted_summary = (state.compacted_summary + " " + compacted).strip()[-4000:]
        state.turns = state.turns[-self.max_turns :]


MEMORY_STORE = SessionMemoryStore()


def validate_json_schema(contract: ToolContract, args: dict[str, Any]) -> None:
    """Small JSON-schema validator for the contracts used by this project."""

    schema = contract.parameters
    required = schema.get("required", [])
    properties = schema.get("properties", {})

    missing = [key for key in required if key not in args]
    if missing:
        raise ToolValidationError(f"{contract.name} missing required fields: {missing}")

    if schema.get("additionalProperties") is False:
        extra = sorted(set(args) - set(properties))
        if extra:
            raise ToolValidationError(f"{contract.name} received unknown fields: {extra}")

    for key, value in args.items():
        rule = properties.get(key, {})
        expected_type = rule.get("type")
        if expected_type == "string" and not isinstance(value, str):
            raise ToolValidationError(f"{contract.name}.{key} must be a string")
        if isinstance(value, str):
            if "minLength" in rule and len(value.strip()) < rule["minLength"]:
                raise ToolValidationError(f"{contract.name}.{key} is too short")
            if "maxLength" in rule and len(value) > rule["maxLength"]:
                raise ToolValidationError(f"{contract.name}.{key} is too long")
            if "enum" in rule and value not in rule["enum"]:
                raise ToolValidationError(
                    f"{contract.name}.{key} must be one of {rule['enum']}"
                )


def check_guardrails(text: str, *, field: str = "topic") -> None:
    """Reject empty, secret-like, or high-risk requests before model calls."""

    normalized = text.strip().lower()
    if not normalized:
        raise GuardrailViolation(f"{field} cannot be empty")
    if SECRET_RE.search(text):
        raise GuardrailViolation(f"{field} appears to contain a secret")
    if any(term in normalized for term in HIGH_RISK_TOPICS):
        raise GuardrailViolation(
            f"{field} requires human review because it may be high risk"
        )


def route_model(task: str, *, high_risk: bool = False) -> dict[str, str]:
    """Return the model route and rationale for a workflow step."""

    if high_risk:
        return MODEL_ROUTES["safety_review"]
    return MODEL_ROUTES[task]


def configure_genai() -> None:
    api_key = os.getenv("GOOGLE_API_KEY")
    if genai is None:
        raise ConfigurationError("google-generativeai is not installed")
    if not api_key:
        raise ConfigurationError("Missing GOOGLE_API_KEY environment variable")
    genai.configure(api_key=api_key)


def call_gemini(prompt: str, *, model_name: str) -> str:
    configure_genai()
    model = genai.GenerativeModel(model_name=model_name)
    response = model.generate_content(prompt)
    return getattr(response, "text", "").strip()


def execute_tool(
    tool_name: str,
    args: dict[str, Any],
    callback: Callable[[dict[str, Any], str], str],
    *,
    route: dict[str, str],
    trace_id: str | None = None,
    session_id: str | None = None,
) -> ToolResult:
    """Validate, run, trace, and convert tool failures into guided errors."""

    started = time.time()
    trace_id = trace_id or str(uuid.uuid4())
    contract = TOOL_CONTRACTS[tool_name]
    TRACE_LOGGER.emit(
        "tool_started",
        trace_id=trace_id,
        session_id=session_id,
        tool=tool_name,
        model=route["model"],
        model_route_reason=route["reason"],
        intent=args,
    )
    try:
        validate_json_schema(contract, args)
        for value in args.values():
            if isinstance(value, str):
                check_guardrails(value, field=tool_name)
        output = callback(args, route["model"])
        result = ToolResult(
            ok=True,
            tool=tool_name,
            output=output,
            model=route["model"],
            latency_ms=int((time.time() - started) * 1000),
        )
        TRACE_LOGGER.emit(
            "tool_completed",
            trace_id=trace_id,
            session_id=session_id,
            tool=tool_name,
            outcome={"ok": True, "length": len(output)},
            latency_ms=result.latency_ms,
        )
        return result
    except (ToolValidationError, GuardrailViolation, ConfigurationError) as exc:
        result = ToolResult(
            ok=False,
            tool=tool_name,
            error=type(exc).__name__,
            guidance=str(exc),
            model=route["model"],
            latency_ms=int((time.time() - started) * 1000),
        )
    except Exception as exc:  # pragma: no cover - provider failure path.
        result = ToolResult(
            ok=False,
            tool=tool_name,
            error=type(exc).__name__,
            guidance="Retry with a narrower prompt or inspect provider status.",
            model=route["model"],
            latency_ms=int((time.time() - started) * 1000),
        )

    TRACE_LOGGER.emit(
        "tool_failed",
        trace_id=trace_id,
        session_id=session_id,
        tool=tool_name,
        outcome=asdict(result),
    )
    return result


def _raise_if_failed(result: ToolResult) -> str:
    if result.ok and result.output is not None:
        return result.output
    raise RuntimeError(f"{result.tool} failed: {result.guidance or result.error}")


def generate_ideas(topic: str, session_summary: str = "") -> str:
    """Brainstorm blog post ideas.

    Args:
        topic: Approved content topic, 3-240 characters.
        session_summary: Optional compacted memory summary for continuity.

    Returns:
        Four to six concise blog ideas.
    """

    route = route_model("ideation")

    def callback(args: dict[str, Any], model_name: str) -> str:
        prompt = (
            f"{AGENT_PERSONAS['IdeaAgent']}\n"
            f"Domain constraints: {DOMAIN_CONSTRAINTS}\n"
            f"Session summary: {args.get('session_summary', '')}\n\n"
            "Brainstorm 4-6 creative blog post ideas for this topic:\n"
            f"{args['topic']}"
        )
        return call_gemini(prompt, model_name=model_name)

    return _raise_if_failed(
        execute_tool(
            "generate_ideas",
            {"topic": topic, "session_summary": session_summary},
            callback,
            route=route,
        )
    )


def write_content(ideas: str, persona: str = "technical writer") -> str:
    """Expand ideas into a draft.

    Args:
        ideas: Ideas generated by IdeaAgent.
        persona: Writing persona for the draft.

    Returns:
        A cohesive article draft.
    """

    route = route_model("drafting")

    def callback(args: dict[str, Any], model_name: str) -> str:
        prompt = (
            f"{AGENT_PERSONAS['WriterAgent']}\n"
            f"Persona: {args.get('persona', persona)}\n"
            f"Domain constraints: {DOMAIN_CONSTRAINTS}\n\n"
            "Expand the following outline into a cohesive 300-500 word blog post. "
            "Include clear assumptions and avoid unsupported claims.\n\n"
            f"{args['ideas']}"
        )
        return call_gemini(prompt, model_name=model_name)

    return _raise_if_failed(
        execute_tool(
            "write_content",
            {"ideas": ideas, "persona": persona},
            callback,
            route=route,
        )
    )


def format_draft(draft: str, style: str = "technical") -> str:
    """Format a draft as Markdown.

    Args:
        draft: Draft produced by WriterAgent.
        style: One of concise, technical, or executive.

    Returns:
        Final Markdown content.
    """

    route = route_model("formatting")

    def callback(args: dict[str, Any], model_name: str) -> str:
        prompt = (
            f"{AGENT_PERSONAS['FormatterAgent']}\n"
            f"Domain constraints: {DOMAIN_CONSTRAINTS}\n"
            f"Style: {args.get('style', style)}\n\n"
            "Format this draft as clean Markdown with headings, sub-headings, "
            "and bullet lists where useful:\n\n"
            f"{args['draft']}"
        )
        return call_gemini(prompt, model_name=model_name)

    return _raise_if_failed(
        execute_tool(
            "format_draft",
            {"draft": draft, "style": style},
            callback,
            route=route,
        )
    )


def needs_human_review(text: str) -> tuple[bool, str | None]:
    lowered = text.lower()
    for term in HIGH_RISK_TOPICS:
        if term in lowered:
            return True, f"Matched high-risk term: {term}"
    if SECRET_RE.search(text) or EMAIL_RE.search(text) or PHONE_RE.search(text):
        return True, "Input may contain personal data or secrets"
    return False, None


def request_human_review(
    *, session_id: str, trace_id: str, reason: str, payload: dict[str, Any]
) -> None:
    """Append a human-in-the-loop review request to a durable queue."""

    HUMAN_REVIEW_QUEUE.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "created_at": time.time(),
        "session_id": session_id,
        "trace_id": trace_id,
        "reason": reason,
        "payload": redact_pii(payload),
        "status": "pending",
    }
    with HUMAN_REVIEW_QUEUE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
    TRACE_LOGGER.emit("human_review_requested", **event)


async def run_content_workflow(
    topic: str,
    *,
    session_id: str | None = None,
    require_review: bool | None = None,
) -> WorkflowResult:
    """Run the full content workflow with memory, tracing, and review hooks."""

    session_id = session_id or str(uuid.uuid4())
    trace_id = str(uuid.uuid4())
    await MEMORY_STORE.append_turn(session_id, "user", topic)
    state = await MEMORY_STORE.load(session_id)

    review_required, review_reason = needs_human_review(topic)
    if require_review is True:
        review_required = True
        review_reason = review_reason or "Caller requested human review"
    if review_required:
        request_human_review(
            session_id=session_id,
            trace_id=trace_id,
            reason=review_reason or "Human review required",
            payload={"topic": topic},
        )

    TRACE_LOGGER.emit(
        "workflow_started",
        trace_id=trace_id,
        session_id=session_id,
        intent={"topic": topic, "review_required": review_required},
    )

    idea_route = route_model("ideation", high_risk=review_required)
    ideas = _raise_if_failed(
        execute_tool(
            "generate_ideas",
            {"topic": topic, "session_summary": state.compacted_summary},
            lambda args, model_name: call_gemini(
                (
                    f"{AGENT_PERSONAS['IdeaAgent']}\n"
                    f"Domain constraints: {DOMAIN_CONSTRAINTS}\n"
                    f"Session summary: {args.get('session_summary', '')}\n\n"
                    f"Brainstorm 4-6 blog post ideas for: {args['topic']}"
                ),
                model_name=model_name,
            ),
            route=idea_route,
            trace_id=trace_id,
            session_id=session_id,
        )
    )

    draft = _raise_if_failed(
        execute_tool(
            "write_content",
            {"ideas": ideas, "persona": state.persona},
            lambda args, model_name: call_gemini(
                (
                    f"{AGENT_PERSONAS['WriterAgent']}\n"
                    f"Domain constraints: {DOMAIN_CONSTRAINTS}\n\n"
                    "Write a 300-500 word technical blog draft from these ideas:\n"
                    f"{args['ideas']}"
                ),
                model_name=model_name,
            ),
            route=route_model("drafting"),
            trace_id=trace_id,
            session_id=session_id,
        )
    )

    formatted = _raise_if_failed(
        execute_tool(
            "format_draft",
            {"draft": draft, "style": "technical"},
            lambda args, model_name: call_gemini(
                (
                    f"{AGENT_PERSONAS['FormatterAgent']}\n"
                    f"Domain constraints: {DOMAIN_CONSTRAINTS}\n\n"
                    f"Format as clean Markdown:\n{args['draft']}"
                ),
                model_name=model_name,
            ),
            route=route_model("formatting"),
            trace_id=trace_id,
            session_id=session_id,
        )
    )

    await MEMORY_STORE.append_turn(session_id, "assistant", formatted)
    TRACE_LOGGER.emit(
        "workflow_completed",
        trace_id=trace_id,
        session_id=session_id,
        outcome={
            "ideas_chars": len(ideas),
            "draft_chars": len(draft),
            "formatted_chars": len(formatted),
            "review_required": review_required,
        },
    )
    return WorkflowResult(
        session_id=session_id,
        trace_id=trace_id,
        ideas=ideas,
        draft=draft,
        formatted=formatted,
        review_required=review_required,
        review_reason=review_reason,
    )


def run_content_workflow_sync(topic: str, *, session_id: str | None = None) -> WorkflowResult:
    return asyncio.run(run_content_workflow(topic, session_id=session_id))


class LocalSequentialAgent:
    """Fallback object when ADK is not installed."""

    name = "ContentAssistant"
    description = "Topic to ideas to draft to Markdown with memory and tracing."

    def run(self, topic: str, session_id: str | None = None) -> WorkflowResult:
        return run_content_workflow_sync(topic, session_id=session_id)


def _build_adk_agent() -> Any:
    if LlmAgent is None or SequentialAgent is None:
        return LocalSequentialAgent()

    topic_agent = LlmAgent(
        name="IdeaAgent",
        model=MODEL_ROUTES["ideation"]["model"],
        description="Brainstorms safe, domain-constrained blog post ideas.",
        instruction=(
            f"{AGENT_PERSONAS['IdeaAgent']} {DOMAIN_CONSTRAINTS} "
            "Use the generate_ideas tool with its JSON schema. If validation "
            "fails, return the tool guidance and ask for a corrected topic."
        ),
        tools=[generate_ideas],
        output_key="ideas",
    )

    draft_agent = LlmAgent(
        name="WriterAgent",
        model=MODEL_ROUTES["drafting"]["model"],
        description="Writes a draft from approved ideas using a stronger model route.",
        instruction=(
            f"{AGENT_PERSONAS['WriterAgent']} {DOMAIN_CONSTRAINTS} "
            "Call write_content with the prior ideas and preserve factual caveats."
        ),
        tools=[write_content],
        output_key="draft",
    )

    format_agent = LlmAgent(
        name="FormatterAgent",
        model=MODEL_ROUTES["formatting"]["model"],
        description="Formats the final draft into clean Markdown.",
        instruction=(
            f"{AGENT_PERSONAS['FormatterAgent']} {DOMAIN_CONSTRAINTS} "
            "Call format_draft and return only Markdown."
        ),
        tools=[format_draft],
        output_key="formatted",
    )

    return SequentialAgent(
        name="ContentAssistant",
        sub_agents=[topic_agent, draft_agent, format_agent],
        description=(
            "A routed content pipeline with JSON tool contracts, guardrails, "
            "persistent memory, human review hooks, and structured tracing."
        ),
    )


with contextlib.suppress(Exception):
    if os.getenv("GOOGLE_API_KEY") and genai is not None:
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

root_agent = _build_adk_agent()

