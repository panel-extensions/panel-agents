"""
Drive a pydantic-ai agent and translate its run into panel-agents events.

``AgentRunner`` streams a run through ``_PanelEventStream``, a
``pydantic_ai.ui.UIEventStream`` subclass, and applies every resulting
event to a ``RunState``. A run-scoped capability reports per-response
usage and resolves tool approvals inline, so a run that pauses for a
human decision stays one run in the UI.

Tools publish artifacts either by awaiting ``publish_artifact(ctx, ...)``
or by returning ``artifact_return(...)``, which shows the model a short
summary while the UI receives the full value.

Questions the agent asks the person through pydantic-ai-harness's
``AskUser(answerer=None)`` are answered the same way as approvals: the
run waits for ``RunState.answer_question`` and continues as the same run.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import re
import time
import uuid
import warnings
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

import param
from pydantic_ai import CancellationToken, CapabilityEvent, CustomEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ModelAPIError, ModelRetry, RunCancelled, ToolFailed
from pydantic_ai.messages import (
    DeferredToolRequestsEvent,
    DeferredToolResultsEvent,
    EnqueuedMessagesEvent,
    FunctionToolResultEvent,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturn,
    ToolReturnPart,
)
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import (
    DeferredToolRequests,
    DeferredToolResults,
    ToolApproved,
    ToolDefinition,
    ToolDenied,
)
from pydantic_ai.toolsets import AbstractToolset, ApprovalRequiredToolset, ToolsetTool
from pydantic_ai.ui import UIEventStream
from pydantic_core import to_jsonable_python

from .. import events as ev
from ..actions import Action, ActionRegistry
from ..capabilities import describe
from ..context import _scope, current_run_id
from ..policy import ApprovalPolicy, _format_timeout
from ..recording import _dump_event
from .cassette import Cassette, CassetteError, Divergence, RecordedFailure, use_cassette
from .model_trace import (
    _METADATA_KEY,
    ModelRequestSummary,
    ModelTraceRecorder,
    _attempt_id,
    _response_cost,
    fingerprint,
    load_messages,
    load_model_calls,
    merge_model_calls,
)

_log = logging.getLogger(__name__)
from ..state import ApprovalRequest, QuestionRequest, RunState, _new_id, _session_id, _session_user

__all__ = [
    "ActionToolset",
    "AgentRunner",
    "Cassette",
    "CassetteError",
    "Divergence",
    "ModelRequestSummary",
    "ModelTraceRecorder",
    "RecordedFailure",
    "artifact_return",
    "fingerprint",
    "load_messages",
    "load_model_calls",
    "merge_model_calls",
    "publish_artifact",
    "report_guardrail",
    "use_cassette",
]

_ARTIFACTS_KEY = "panel_agents.artifacts"

_DENIED_MESSAGE = "The user denied this tool call."

# pydantic-ai-harness's AskUser tool, matched by name so the adapter does not need the harness to import.
_QUESTION_TOOL = "ask_user_question"

_UNADMITTED_MESSAGE = "Another request with this tool call id is still waiting, so this call cannot be decided."
_QUESTION_UNANSWERED = "The run ended before the questions were answered."


def _question(value: Any) -> dict[str, Any]:
    value = value if isinstance(value, dict) else {}
    options = [o if isinstance(o, dict) else {"label": str(o)} for o in value.get("options") or []]
    return {
        "header": str(value.get("header") or ""), "question": str(value.get("question") or ""),
        "options": [{"label": str(o.get("label") or ""), "description": o.get("description")} for o in options],
        "multi_select": bool(value.get("multi_select")),
    }


def _questions(requests: DeferredToolRequests, call: ToolCallPart) -> list[dict[str, Any]] | None:
    """The questions an ``ask_user_question`` call deferred, or None for any other deferred call."""
    kind = getattr(requests, "kind", None)
    # A toolset wrapper such as PrefixTools may have prefixed the tool's name.
    if kind is None or not call.tool_name.endswith(_QUESTION_TOOL) or kind(call.tool_call_id) != "question":
        return None
    # The questions as the tool received them, after any hook rewrote the call's arguments.
    questions = (requests.metadata.get(call.tool_call_id) or {}).get("questions")
    if questions is None:
        questions = call.args_as_dict().get("questions")
    return [_question(q) for q in questions] if isinstance(questions, list) else None


def _question_asked(requests: DeferredToolRequests, call: ToolCallPart, answerable: bool) -> ev.QuestionAsked | None:
    if (questions := _questions(requests, call)) is None:
        return None
    request_id = (requests.metadata.get(call.tool_call_id) or {}).get("request_id")
    return ev.QuestionAsked(
        tool_call_id=call.tool_call_id, tool_name=call.tool_name, questions=questions, answerable=answerable,
        request_id=request_id if isinstance(request_id, str) else None,
    )


def _question_result(request: QuestionRequest | ev.QuestionAsked, answered: bool = True) -> Any:
    """What the asking tool returns to the model for the answered or declined ``request``."""
    # Only the harness defers question calls, so it is installed whenever one arrives.
    from pydantic_ai_harness.ask_user import AskUserAnswer, AskUserRequest, AskUserResponse, Question, ask_user_result

    asked = AskUserRequest(
        questions=tuple(Question.model_validate(q) for q in request.questions), id=request.request_id or request.tool_call_id,
    )
    if not answered or request.status != "answered":
        return ask_user_result(asked, AskUserResponse(cancelled=True))
    answers = tuple(
        AskUserAnswer(header=a["header"], selected=tuple(a["selected"]), custom_answer=a["custom_answer"])
        for a in request.answers
    )
    return ask_user_result(asked, AskUserResponse(answers=answers))


@dataclass(kw_only=True)
class _ArtifactEvent(CustomEvent, name="panel_agents.artifact"):
    """Publishes a version of an artifact; emitted from tools via ``publish_artifact``."""

    artifact_id: str
    value: Any = None
    title: str | None = None
    kind: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    applied: bool = False


@dataclass(kw_only=True)
class _ModelRequestEvent(CapabilityEvent, namespace="panel_agents"):
    request_id: str
    model: str | None = None


@dataclass(kw_only=True)
class _UsageEvent(CapabilityEvent, namespace="panel_agents"):
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float | None = None
    duration: float | None = None
    request_id: str | None = None
    tool_call_ids: list[str] = field(default_factory=list)
    error: str | None = None
    finish_reason: str | None = None
    provider_response_id: str | None = None
    attempt_of: str | None = None
    started: datetime | None = None


async def publish_artifact(
    ctx: RunContext[Any],
    artifact_id: str,
    value: Any,
    *,
    title: str | None = None,
    kind: str | None = None,
    metadata: dict[str, Any] | None = None,
    applied: bool = False,
) -> None:
    """
    Publish a new version of an artifact from inside an async tool.

    The event is stamped with the calling tool's ``tool_call_id`` and
    reaches the UI in stream order, before the tool's result. Pass
    ``applied=True`` when the tool edited a host document in place and
    ``value`` is what the document now holds.
    """
    await ctx.emit(_ArtifactEvent(
        artifact_id=artifact_id, value=value, title=title, kind=kind, metadata=metadata or {}, applied=applied,
    ))


def artifact_return(
    return_value: Any,
    artifact_id: str,
    value: Any,
    *,
    title: str | None = None,
    kind: str | None = None,
    metadata: dict[str, Any] | None = None,
    applied: bool = False,
) -> ToolReturn:
    """
    Return ``return_value`` to the model and publish ``value`` as an artifact.

    Works from sync and async tools. The artifact travels in the tool
    return's metadata, which pydantic-ai never sends to the model. See
    ``publish_artifact`` for ``applied``.
    """
    artifact = _ArtifactEvent(
        artifact_id=artifact_id, value=value, title=title, kind=kind, metadata=metadata or {}, applied=applied,
    )
    return ToolReturn(return_value=return_value, metadata={_ARTIFACTS_KEY: [artifact]})


@dataclass
class _RecordingApprovalToolset(ApprovalRequiredToolset[Any]):
    """Applies the approval policy and keeps each tool's validator, to check edited arguments with it."""

    runner: Any = None

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: Any) -> Any:
        self.runner._validators[name] = tool.args_validator
        # The response that called the tool is complete in the history by now.
        self.runner._trace(ctx.messages)
        with _scope(run_id=ctx.run_id or self.runner.run_id, tool_call_id=ctx.tool_call_id, actor="agent"):
            return await super().call_tool(name, tool_args, ctx, tool)


_URL_TAIL = re.compile(r"(https?://[^\s?#]+)[?#]\S*")


def _error_message(error: BaseException, limit: int = 300) -> str:
    """A short message for a failed run: a provider's refusal is reduced to its own message and status."""
    text = str(error) or type(error).__name__
    if isinstance(error, ModelAPIError):
        body = error.body
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            body = body["error"]
        message = body.get("message") if isinstance(body, dict) else None
        status = getattr(error, "status_code", None)
        text = "The model provider refused the request" + (f" ({status})" if status else "")
        if isinstance(message, str) and message.strip():
            text += f": {message.strip()}"
    text = _URL_TAIL.sub(r"\1", " ".join(text.split()))
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _shorten(text: str, limit: int = 80) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


_MISSING_KEY = re.compile(r"`?([A-Z][A-Z0-9_]*_API_KEY)`? environment variable")


def _reason(error: Exception) -> str:
    """
    Why a model cannot be used, in a line for the person picking it: a
    missing API key is named in a short sentence, other errors give their
    first line without an installation hint after a dash.
    """
    _log.debug("Model unavailable: %s", error)
    if (key := _MISSING_KEY.search(str(error))) is not None:
        return f"Set {key.group(1)} to use this model"
    lines = str(error).strip().splitlines()
    reason = lines[0].split(" \u2014 ")[0].rstrip(" ,;") if lines else ""
    return reason or type(error).__name__


def _with_defaults(args: dict[str, Any], schema: dict[str, Any] | None) -> dict[str, Any]:
    # Edited arguments are checked as the tool will see them, with omitted defaults filled in.
    properties = (schema or {}).get("properties", {})
    return {**{k: p["default"] for k, p in properties.items() if isinstance(p, dict) and "default" in p}, **args}


@dataclass
class _ActionArgsValidator:

    action: Action

    def validate_json(self, input: str | bytes | bytearray, *, allow_partial: Any = False, **kwargs: Any) -> dict[str, Any]:
        return self.action.validate_json(input)

    def validate_python(self, input: Any, *, allow_partial: Any = False, **kwargs: Any) -> dict[str, Any]:
        return self.action.validate(input)


class ActionToolset(AbstractToolset[Any]):
    """
    Exposes the actions of an ``ActionRegistry`` as pydantic-ai tools.

    Each tool has the action's name, description and JSON schema, and
    runs the action in the registry's Panel session. Actions registered
    or removed during a session are picked up on the next model request.
    An exception raised by an action is reported to the model as a
    failed tool call instead of ending the run.
    """

    def __init__(self, registry: ActionRegistry, *, id: str | None = None, max_retries: int = 1):
        self.registry = registry
        self.max_retries = max_retries
        self._id = id

    @property
    def id(self) -> str | None:
        return self._id

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        return {
            action.name: ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(name=action.name, description=action.description, parameters_json_schema=action.parameters),
                max_retries=self.max_retries,
                args_validator=_ActionArgsValidator(action),
            )
            for action in self.registry
        }

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]) -> Any:
        action = self.registry.actions.get(name)
        if action is None:
            raise ToolFailed(f"The action {name!r} is no longer available.")
        try:
            return await self.registry._invoke_validated(action, tool_args)
        except (ApprovalRequired, CallDeferred, ModelRetry, ToolFailed):
            raise
        except Exception as e:
            raise ToolFailed(f"{type(e).__name__}: {e}") from e


@dataclass(kw_only=True)
class _GuardrailEvent(CapabilityEvent, namespace="panel_agents"):
    name: str
    stage: str
    action: str
    message: str = ""


_GUARDRAIL_KEY = "panel_agents.guardrail"

_SEVERITY = {"block": "block", "raise": "block", "retry": "warning", "replace": "warning", "approve": "info"}

_GUARDRAIL_MESSAGES = {
    "replace": "The guardrail changed the {what}.",
    "approve": "The guardrail asked for approval of this call.",
    "retry": "The guardrail asked the model to try again.",
}

_WHAT = {"input": "prompt", "output": "output", "tool_args": "tool arguments", "tool_result": "tool result"}

# Guardrail events not yet streamed, by run: if the run fails first, the runner applies them itself.
_unstreamed: dict[str, list[_GuardrailEvent]] = {}

# Flagged calls awaiting approval are forgotten oldest first, so denied ones don't pile up.
_MAX_ESCALATED = 256


def _stage(ctx: RunContext[Any], value: Any) -> str:
    # Matched by name so the adapter does not need pydantic-ai-harness to import.
    kind = type(value).__name__
    if kind == "ToolResultInfo":
        return "tool_result"
    if kind == "ToolCallInfo":
        return "tool_args"
    return "output" if ctx.messages and isinstance(ctx.messages[-1], ModelResponse) else "input"


def _takes_ctx(guard: Any) -> bool:
    # Mirrors the harness: a second positional parameter means the guard wants the run context first.
    try:
        try:
            parameters = list(inspect.signature(guard, eval_str=True).parameters.values())
        except NameError:
            parameters = list(inspect.signature(guard).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = [p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if len(positional) < 2:
        return len(parameters) > 1 and any(p.kind is p.VAR_POSITIONAL for p in parameters)
    if positional[1].default is inspect.Parameter.empty:
        return True
    annotation = positional[0].annotation
    if annotation in (inspect.Parameter.empty, Any, object) or isinstance(annotation, str):
        return True
    return "RunContext" in repr(annotation)


def report_guardrail(guard: Any, name: str | None = None, *, escalate: bool = False) -> Any:
    """
    Wrap a pydantic-ai-harness guard so every verdict other than allow is
    shown in the UI as a ``GuardrailFired`` event.

    Pass the result wherever the guard went: ``InputGuardrail``,
    ``OutputGuardrail`` or ``ToolGuardrail``. Like the harness, the guard is
    called with the run context and the value when it takes two positional
    parameters and with the value alone otherwise, so the harness's
    detectors work too, and may return a ``GuardrailResult`` or a bool. A
    sequence of guards is wrapped guard by guard and still runs as a chain.
    ``name`` labels the event and defaults to the guard's function name.

    With ``escalate``, a tool call the guard blocks is put to a person
    instead, as an approval showing the guard's reason; approving it runs
    the call. It applies to ``ToolGuardrail(guard=...)`` only.
    """
    if not callable(guard) and isinstance(guard, Sequence) and not isinstance(guard, (str, bytes)):
        return [report_guardrail(g, name, escalate=escalate) for g in guard]
    if not callable(guard):
        raise TypeError(f"report_guardrail expects a guard or a sequence of guards, got {type(guard).__name__}.")
    from pydantic_ai_harness.guardrails import GuardrailError, GuardrailResult

    label = name or getattr(guard, "__name__", None) or type(guard).__name__
    takes_ctx = _takes_ctx(guard)
    escalated: dict[str | None, str] = {}

    async def emit(ctx: RunContext[Any], stage: str, action: str, message: str):
        event = _GuardrailEvent(name=label, stage=stage, action=action, message=message)
        if stage.startswith("tool"):
            event.tool_call_id, event.tool_name = ctx.tool_call_id, ctx.tool_name
        # The harness may end the run after this returns (a blocked output raises), and the stream with
        # it. Only an AgentRunner's own run is stashed: it is the one that applies and clears the stash.
        if ctx.run_id and current_run_id() == ctx.run_id:
            _unstreamed.setdefault(ctx.run_id, []).append(event)
        await ctx.emit(event)

    async def ask(ctx: RunContext[Any], stage: str, message: str, flagged: str | None = None):
        if flagged is not None:
            escalated[ctx.tool_call_id] = flagged
            while len(escalated) > _MAX_ESCALATED:
                escalated.pop(next(iter(escalated)))
        await emit(ctx, stage, "approve", message)
        raise ApprovalRequired(metadata={_GUARDRAIL_KEY: {"name": label, "message": message}})

    async def reported(ctx: RunContext[Any], value: Any) -> Any:
        stage = _stage(ctx, value)
        try:
            verdict = guard(ctx, value) if takes_ctx else guard(value)
            if inspect.isawaitable(verdict):
                verdict = await verdict
        except GuardrailError as e:
            await emit(ctx, stage, "raise", str(e) or f"The guardrail stopped the run at the {_WHAT[stage]}.")
            raise
        if not isinstance(verdict, GuardrailResult):
            if not isinstance(verdict, bool):
                warnings.warn(
                    f"Guard {label} returned {type(verdict).__name__}, which is read for truthiness, so a truthy "
                    "label such as 'unsafe' allows the value. Return bool(...) or a GuardrailResult.",
                    UserWarning, stacklevel=2,
                )
            verdict = GuardrailResult.allow() if verdict else GuardrailResult.block()
        if verdict.action == "allow":
            if stage == "tool_args":
                escalated.pop(ctx.tool_call_id, None)
            return verdict
        if stage == "tool_args" and verdict.action == "approve":
            # The harness evaluates the guard again once the call is approved; that is not a new verdict.
            if ctx.tool_call_approved:
                return GuardrailResult.allow()
            await ask(ctx, stage, verdict.message or _GUARDRAIL_MESSAGES["approve"])
        if escalate and stage == "tool_args" and verdict.action == "block":
            # Only this guard's own approval of the arguments it flagged lets the call through, not
            # an approval from a policy or one with edited arguments.
            flagged = json.dumps(dict(value.args), sort_keys=True, default=str)
            if ctx.tool_call_approved:
                if escalated.pop(ctx.tool_call_id, None) == flagged:
                    return GuardrailResult.allow()
                # pydantic-ai cannot ask again about an approved call, so arguments the guard did not
                # put to a person are refused instead.
                message = verdict.message or "The guardrail blocked the tool arguments."
                await emit(ctx, stage, "block", message)
                return verdict
            await ask(ctx, stage, verdict.message or "The guardrail flagged this call.", flagged)
        message = verdict.message or _GUARDRAIL_MESSAGES.get(verdict.action, "The guardrail blocked the {what}.")
        await emit(ctx, stage, verdict.action, message.format(what=_WHAT[stage]))
        return verdict

    reported.__name__ = label
    return reported


def _guardrail_fired(event: _GuardrailEvent) -> ev.GuardrailFired:
    return ev.GuardrailFired(
        name=event.name, message=event.message, severity=_SEVERITY.get(event.action, "warning"),
        stage=event.stage, action=event.action, tool_call_id=event.tool_call_id, tool_name=event.tool_name,
    )


@dataclass(kw_only=True)
class _CompactionEvent(CapabilityEvent, namespace="panel_agents"):
    messages_before: int
    messages_after: int
    messages_changed: int = 0
    receipt: str | None = None


_CAPABILITY_BASE_FIELDS = frozenset(("kind", "capability_id", "tool_call_id", "tool_name", "event_kind"))

_TOOL_BUDGET_REFUSAL = "pydantic-ai-harness.tool_budgets.refusal"

_CLIP = 2000


def _clip(value: Any) -> Any:
    # Capability events can carry whole files or tool outputs; the UI and recordings only need their gist.
    if isinstance(value, str):
        return value if len(value) <= _CLIP else value[: _CLIP - 1] + "…"
    if isinstance(value, dict):
        return {k: _clip(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clip(v) for v in value]
    return value


def _event_data(event: Any) -> dict[str, Any]:
    fields = dataclasses.fields(event) if dataclasses.is_dataclass(event) else ()
    data = {f.name: getattr(event, f.name) for f in fields if f.name not in _CAPABILITY_BASE_FIELDS}
    return _clip(to_jsonable_python(data, fallback=str))


def _capability_reported(kind: str, data: dict[str, Any], **params) -> ev.CapabilityReported:
    severity, summary = describe(kind, data)
    return ev.CapabilityReported(kind=kind, summary=summary, severity=severity, data=data, **params)


def _part_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "\n".join(_part_text(c) for c in content)
    text = to_jsonable_python(content, fallback=str)
    return text if isinstance(text, str) else json.dumps(text, default=str)


def _notice_kind(part: Any) -> str | None:
    # Capability parts (pydantic-ai's CapabilityPart, newer than our floor) carry a namespaced kind and a source.
    kind = getattr(part, "kind", None)
    if isinstance(kind, str) and "." in kind and hasattr(part, "source") and hasattr(part, "content"):
        return kind
    return None


def _notice(part: Any, kind: str) -> ev.NoticeInjected:
    severity, summary = describe(kind)
    return ev.NoticeInjected(kind=kind, content=_clip(_part_text(part.content)), summary=summary, severity=severity)


def _without_system_prompts(message: Any) -> Any:
    # Dynamic system prompts are re-evaluated on every run, which is not compaction.
    if isinstance(message, ModelRequest):
        return [p for p in message.parts if not isinstance(p, SystemPromptPart)]
    return message


def _same(a: Any, b: Any) -> bool:
    return a is b or _without_system_prompts(a) == _without_system_prompts(b)


def _kept(sent: list[Any], known: list[Any]) -> bool:
    """Whether ``sent`` starts with every message of ``known``, unchanged."""
    return len(sent) >= len(known) and all(_same(a, b) for a, b in zip(sent, known, strict=False))


def _receipt(messages: list[Any]) -> str | None:
    for message in reversed(messages):
        for part in getattr(message, "parts", ()):
            if _notice_kind(part) == "compaction.receipt":
                return _part_text(part.content)
    return None


def _deciders(ctx: RunContext[Any], runner: AgentRunner) -> list[str]:
    """Names of the run's other capabilities that can resolve deferred tool calls, e.g. ApprovalReviewer."""
    try:
        capabilities = getattr(ctx, "capabilities", None) or {}
    except Exception:
        return []
    base = AbstractCapability.handle_deferred_tool_calls
    names = []
    for capability in capabilities.values():
        if getattr(capability, "runner", None) is runner or getattr(type(capability), "handle_deferred_tool_calls", base) is base:
            continue
        names.append(type(capability).__name__)
    return list(dict.fromkeys(names))


_REQUESTS_TIMEOUT = 5


def _request_id(message: Any) -> str | None:
    return ((message.metadata or {}).get(_METADATA_KEY) or {}).get("request_id") if isinstance(message, ModelResponse) else None


@dataclass
class _RunCapability(AbstractCapability[Any]):
    """Run-scoped hooks that need the run context rather than the event stream."""

    runner: AgentRunner | None = None
    request: dict[str, Any] | None = None
    messages: list[Any] = field(default_factory=list)
    prior: list[Any] = field(default_factory=list)
    """The history the run was given."""
    made: list[Any] = field(default_factory=list)
    """The run's own messages as they were made, before any compaction."""
    compacted: bool = False
    _sent: list[Any] | None = None

    async def before_run(self, ctx: RunContext[Any]) -> None:
        deciders = _deciders(ctx, self.runner)
        self.runner._stream.decider = deciders[0] if len(deciders) == 1 else "agent"
        policy = self.runner.approval_policy
        if deciders and policy is not None and any(rule.approvers is not None for rule in policy.rules):
            _log.warning(
                "%s decide deferred tool calls before AgentRunner does, without the approval policy's approvers check.",
                ", ".join(deciders),
            )

    def _record(self, sent: list[Any], response: ModelResponse) -> _CompactionEvent | None:
        known = self._sent if self._sent is not None else self.prior
        kept = _kept(sent, known)
        last = max((i for i, m in enumerate(sent) if isinstance(m, ModelResponse)), default=-1)
        # The first request's new messages are what follows the history the run was given.
        new = sent[len(known):] if self._sent is None and kept else sent[last + 1:]
        event = None
        if not kept:
            self.compacted = True
            changed = sum(not _same(a, b) for a, b in zip(sent, known, strict=False)) if len(sent) >= len(known) else 0
            event = _CompactionEvent(
                messages_before=len(known) + len(new), messages_after=len(sent), messages_changed=changed, receipt=_receipt(sent),
            )
        self.made = [*self.made, *new, response]
        self._sent = [*sent, response]
        return event

    def run_messages(self, messages: list[Any]) -> list[Any]:
        """The messages this run added to ``messages``, its final history, as they were before any compaction."""
        if not self.compacted:
            return list(messages[len(self.prior):])
        last = _request_id(self.made[-1]) if self.made else None
        end = next((i for i in range(len(messages) - 1, -1, -1) if last is not None and _request_id(messages[i]) == last), None)
        return [*self.made, *messages[end + 1:]] if end is not None else list(self.made)

    async def prepare_tools(self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        self.runner._tool_defs.update({td.name: td for td in tool_defs})
        return tool_defs

    def get_wrapper_toolset(self, toolset: AbstractToolset[Any]) -> AbstractToolset[Any] | None:
        runner = self.runner

        def needs_approval(ctx: RunContext[Any], tool_def: ToolDefinition, args: dict[str, Any]) -> bool:
            # The validated arguments, defaults included, are what approvals are shown and checked against.
            validated = to_jsonable_python(args, fallback=str)
            if ctx.tool_call_id:
                runner._validated[ctx.tool_call_id] = validated
            policy = runner.approval_policy
            if policy is None:
                return False
            if type(policy).requires_approval is not ApprovalPolicy.requires_approval:
                # An overridden hook stays authoritative; it gives no validated match, so nothing it asks for is
                # offered for the chat.
                match = (policy.rule_for(tool_def.name, validated), False)
                if ctx.tool_call_id:
                    runner._matches[ctx.tool_call_id] = match
                return bool(policy.requires_approval(tool_def.name, validated))
            # The rule's ``when`` runs once per call: the request, its timeout and whether it may be granted all
            # follow this one match, so a predicate failing only sometimes cannot ask once and grant later.
            match = policy._first(tool_def.name, validated)
            if ctx.tool_call_id:
                runner._matches[ctx.tool_call_id] = match
            return policy._requires(match, tool_def.name, runner.state.chat_grants, runner._conversation, tool_def)

        return _RecordingApprovalToolset(toolset, needs_approval, runner=runner)

    async def before_model_request(self, ctx: RunContext[Any], request_context: Any) -> Any:
        self.messages = ctx.messages
        self.request = {
            "model": request_context.model.model_name, "started": time.perf_counter(),
            "timestamp": datetime.now(UTC).isoformat(), "request_id": uuid.uuid4().hex,
        }
        self.runner._trace(ctx.messages)
        await ctx.emit(_ModelRequestEvent(request_id=self.request["request_id"], model=self.request["model"]))
        return request_context

    async def after_model_request(self, ctx: RunContext[Any], *, request_context: Any, response: ModelResponse) -> ModelResponse:
        request, self.request = self.request, None
        duration = time.perf_counter() - request["started"] if request else None
        request_id = request["request_id"] if request else uuid.uuid4().hex
        stamp = {
            "duration": duration, "fingerprint": fingerprint(request_context.model_request_parameters, ctx.messages),
            "request_id": request_id,
        }
        response = replace(response, metadata={**(response.metadata or {}), _METADATA_KEY: stamp})
        if (compaction := self._record(list(ctx.messages), response)) is not None:
            await ctx.emit(compaction)
        for i, attempt in enumerate(getattr(response, "failed_attempts", None) or [], start=1):
            usage = attempt.usage
            cost = getattr(usage, "cost", None) if usage is not None else None
            await ctx.emit(_UsageEvent(
                model=attempt.model_name, input_tokens=usage.input_tokens if usage else 0,
                output_tokens=usage.output_tokens if usage else 0, cached_tokens=usage.cache_read_tokens if usage else 0,
                cost_usd=float(cost) if cost is not None else None, duration=attempt.duration.total_seconds(),
                request_id=_attempt_id(request_id, i), attempt_of=request_id, started=attempt.timestamp,
                error=_shorten(attempt.error or "Response rejected", 300),
            ))
        usage = response.usage
        await ctx.emit(_UsageEvent(
            model=response.model_name, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
            cached_tokens=usage.cache_read_tokens, cost_usd=_response_cost(response), duration=duration,
            request_id=request_id, tool_call_ids=[p.tool_call_id for p in response.parts if isinstance(p, ToolCallPart)],
            finish_reason=response.finish_reason, provider_response_id=response.provider_response_id,
        ))
        return response

    def failed_request(self) -> dict[str, Any] | None:
        """The model request that was in flight when the run ended early, if any."""
        if self.request is None:
            return None
        request = dict(self.request)
        request["duration"] = time.perf_counter() - request.pop("started")
        return request

    def stamp_interrupted(self, messages: list[Any]):
        # A response cut off by a cancellation never reaches after_model_request, but its duration is known.
        request = self.failed_request()
        response = messages[-1] if messages else None
        if request is None or not isinstance(response, ModelResponse) or getattr(response, "state", None) != "interrupted":
            return
        if _METADATA_KEY not in (response.metadata or {}):
            response.metadata = {
                **(response.metadata or {}),
                _METADATA_KEY: {"duration": request["duration"], "request_id": request["request_id"]},
            }

    async def handle_deferred_tool_calls(self, ctx: RunContext[Any], *, requests: DeferredToolRequests) -> DeferredToolResults | None:
        # External calls (CallDeferred) are left unresolved so the run ends with them as its output.
        if not requests.approvals:
            return None
        runner = self.runner
        # Cards are shown only for the calls still undecided here, so one a reviewer approved never asks a person.
        await runner._show_approvals(requests)
        decisions = await asyncio.gather(*(runner._decide(call) for call in requests.approvals))
        approvals: dict[str, ToolApproved | ToolDenied] = {}
        for call, decision in zip(requests.approvals, decisions, strict=True):
            if not decision.approved:
                approvals[call.tool_call_id] = ToolDenied(decision.reason or _DENIED_MESSAGE)
                continue
            proposed = runner._validated.get(call.tool_call_id, call.args_as_dict())
            # The state only accepts permitted decisions; this guards against a policy changed in between.
            request = runner.state.approvals.get(call.tool_call_id)
            if not runner._owns(request):
                approvals[call.tool_call_id] = ToolDenied(_UNADMITTED_MESSAGE)
                continue
            if message := runner._refusal(request, decision.user, decision.args, True):
                runner.state.apply(ev.ToolCallResult(tool_call_id=call.tool_call_id, content=message, is_error=True, run_id=runner.run_id))
                approvals[call.tool_call_id] = ToolDenied(message)
                continue
            edited = decision.args is not None and decision.args != proposed
            approvals[call.tool_call_id] = ToolApproved(override_args=decision.args if edited else None)
        return DeferredToolResults(approvals=approvals)


@dataclass
class _QuestionCapability(AbstractCapability[Any]):
    """
    Answers the questions of ``ask_user_question`` calls from the UI. It
    runs after every other deferred-call handler, so an ``AskUser`` with an
    answerer of its own still answers its questions itself.
    """

    runner: AgentRunner | None = None

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position="innermost")

    async def handle_deferred_tool_calls(self, ctx: RunContext[Any], *, requests: DeferredToolRequests) -> DeferredToolResults | None:
        asked = [(call, event) for call in requests.calls if (event := _question_asked(requests, call, True)) is not None]
        if not asked:
            return None
        runner = self.runner
        for _, event in asked:
            # Only now is it known that no answerer of the run's own took the call, so the person may answer it.
            event.run_id = runner.run_id
            runner.state.apply(event)
        # A call whose request the state did not admit for this run, e.g. another run waits on the same id, is declined.
        owned = {call.tool_call_id for call, _ in asked if runner._owns(runner.state.questions.get(call.tool_call_id))}
        await asyncio.gather(*(runner._wait_for_answer(tool_call_id) for tool_call_id in owned))
        results, answered_by = {}, {}
        for call, event in asked:
            request = runner.state.questions.get(call.tool_call_id)
            if call.tool_call_id not in owned:
                results[call.tool_call_id] = _question_result(event, answered=False)
                continue
            results[call.tool_call_id] = _question_result(request)
            if request.user:
                answered_by[call.tool_call_id] = request.user
        return DeferredToolResults(calls=results, answered_by=answered_by)


@dataclass
class _PanelEventStream(UIEventStream[None, ev.Event, Any, Any]):
    """Translates pydantic-ai stream events into panel-agents events."""

    run_id: str = field(default_factory=lambda: _new_id("run-"))
    thread_id: str | None = None
    agent_name: str | None = None
    input: Any = None
    user: str | None = None
    session_id: str | None = None
    conversation_id: str | None = None
    tool_defs: dict[str, ToolDefinition] = field(default_factory=dict)
    validated_args: dict[str, dict[str, Any]] = field(default_factory=dict)
    matches: dict[str, tuple[Any, bool]] = field(default_factory=dict)
    approval_policy: ApprovalPolicy | None = None
    decider: str = "agent"
    """Who decided approvals the runner did not put to a person: the run's one other deferred-call handler, if it has one."""
    requests_changed: asyncio.Condition = field(default_factory=asyncio.Condition)

    error: Exception | None = None
    _requested: dict[str, ev.ApprovalRequested] = field(default_factory=dict)
    _shown: set[str] = field(default_factory=set)
    _text_id: str | None = None
    _thinking_id: str | None = None
    _response_text_id: str | None = None
    _handling_event: bool = False

    def encode_event(self, event: ev.Event) -> str:
        return f"data: {_dump_event(event)}\n\n"

    def _stamp(self, event: ev.Event) -> ev.Event:
        event.run_id = self.run_id
        return event

    async def handle_event(self, event: Any) -> AsyncIterator[ev.Event]:
        self._handling_event = True
        try:
            async for e in super().handle_event(event):
                yield self._stamp(e)
        finally:
            self._handling_event = False

    async def before_stream(self) -> AsyncIterator[ev.Event]:
        yield ev.RunStarted(
            run_id=self.run_id, thread_id=self.thread_id, agent_name=self.agent_name, input=self.input, user=self.user,
            session_id=self.session_id, conversation_id=self.conversation_id,
        )

    async def after_stream(self) -> AsyncIterator[ev.Event]:
        if self.error is None and self._result is not None:
            yield ev.RunFinished(run_id=self.run_id, result=self._result.output)

    async def on_error(self, error: Exception) -> AsyncIterator[ev.Event]:
        self.error = error
        code = "cancelled" if isinstance(error, RunCancelled) else type(error).__name__
        yield ev.RunError(run_id=self.run_id, message=_error_message(error), code=code)

    async def before_response(self) -> AsyncIterator[ev.Event]:
        self._response_text_id = None
        return
        yield

    async def handle_text_start(self, part: TextPart, follows_text: bool = False) -> AsyncIterator[ev.Event]:
        if not follows_text or self._text_id is None:
            self._text_id = self._response_text_id = _new_id("msg-")
            yield ev.TextMessageStart(message_id=self._text_id)
        if part.content:
            yield ev.TextMessageContent(message_id=self._text_id, delta=part.content)

    async def handle_text_delta(self, delta: TextPartDelta) -> AsyncIterator[ev.Event]:
        if delta.content_delta and self._text_id:
            yield ev.TextMessageContent(message_id=self._text_id, delta=delta.content_delta)

    async def handle_text_end(self, part: TextPart, followed_by_text: bool = False) -> AsyncIterator[ev.Event]:
        if not followed_by_text and self._text_id:
            yield ev.TextMessageEnd(message_id=self._text_id)
            self._text_id = None

    async def handle_thinking_start(self, part: ThinkingPart, follows_thinking: bool = False) -> AsyncIterator[ev.Event]:
        if not follows_thinking or self._thinking_id is None:
            self._thinking_id = _new_id("think-")
            yield ev.ThinkingStart(message_id=self._thinking_id)
        if part.content:
            yield ev.ThinkingContent(message_id=self._thinking_id, delta=part.content)

    async def handle_thinking_delta(self, delta: ThinkingPartDelta) -> AsyncIterator[ev.Event]:
        if delta.content_delta and self._thinking_id:
            yield ev.ThinkingContent(message_id=self._thinking_id, delta=delta.content_delta)

    async def handle_thinking_end(self, part: ThinkingPart, followed_by_thinking: bool = False) -> AsyncIterator[ev.Event]:
        if not followed_by_thinking and self._thinking_id:
            yield ev.ThinkingEnd(message_id=self._thinking_id)
            self._thinking_id = None

    async def handle_tool_call_start(self, part: ToolCallPart) -> AsyncIterator[ev.Event]:
        yield ev.ToolCallStart(tool_call_id=part.tool_call_id, tool_name=part.tool_name, parent_message_id=self._response_text_id)
        if part.args:
            # A str may be a partial JSON fragment completed by later deltas, so pass it through raw.
            yield ev.ToolCallArgs(tool_call_id=part.tool_call_id, delta=part.args if isinstance(part.args, str) else part.args_as_json_str())

    async def handle_tool_call_delta(self, delta: ToolCallPartDelta) -> AsyncIterator[ev.Event]:
        tool_call_id = delta.tool_call_id or (self._open_part.tool_call_id if isinstance(self._open_part, ToolCallPart) else None)
        if delta.args_delta is None or tool_call_id is None:
            return
        args = delta.args_delta if isinstance(delta.args_delta, str) else json.dumps(delta.args_delta)
        yield ev.ToolCallArgs(tool_call_id=tool_call_id, delta=args)

    async def handle_tool_call_end(self, part: ToolCallPart) -> AsyncIterator[ev.Event]:
        # On a stream error pydantic-ai's error path calls handle_part_end directly, outside handle_event;
        # the arguments never finished streaming, so the call stays pending and the RunError marks it not run.
        if self._handling_event:
            yield ev.ToolCallEnd(tool_call_id=part.tool_call_id)

    async def handle_deferred_tool_requests(self, event: DeferredToolRequestsEvent) -> AsyncIterator[ev.Event]:
        # The requests are only shown once the run's deferred-call handlers had their say: see AgentRunner._show_approvals.
        for call in event.requests.approvals:
            self._requested[call.tool_call_id] = self.approval_request(call, event.requests.metadata)
        async with self.requests_changed:
            self.requests_changed.notify_all()
        for call in event.requests.calls:
            # Shown read-only until _QuestionCapability receives the call: an AskUser answerer may answer it first.
            if (asked := _question_asked(event.requests, call, False)) is not None:
                yield asked

    def approval_request(self, call: ToolCallPart, metadata: dict[str, Any]) -> ev.ApprovalRequested:
        tool_def = self.tool_defs.get(call.tool_name)
        args = self.validated_args.get(call.tool_call_id, call.args_as_dict())
        policy = self.approval_policy
        match = None
        if policy is not None:
            match = self.matches.get(call.tool_call_id) or policy._first(call.tool_name, args)
        rule, clean = match or (None, True)
        guardrail = (metadata.get(call.tool_call_id) or {}).get(_GUARDRAIL_KEY)
        return self._stamp(ev.ApprovalRequested(
            tool_call_id=call.tool_call_id, tool_name=call.tool_name, args=args,
            schema=tool_def.parameters_json_schema if tool_def else None,
            description=tool_def.description if tool_def else None,
            labels=dict(rule.labels) if rule is not None and rule.labels else None,
            reason=f"{guardrail['name']}: {guardrail['message']}" if guardrail else None,
            timeout=policy._timeout(rule) if policy is not None else None,
            grant=policy._grant_key(
                rule, clean, call.tool_name, self.conversation_id, tool_def,
            ) if policy is not None and rule is not None else None,
        ))

    async def handle_deferred_tool_results(self, event: DeferredToolResultsEvent) -> AsyncIterator[ev.Event]:
        # Calls another handler decided before the runner's own, e.g. ApprovalReviewer, are recorded with who decided.
        for tool_call_id, result in event.results.approvals.items():
            requested = self._requested.get(tool_call_id)
            if tool_call_id in self._shown or requested is None:
                continue
            self._shown.add(tool_call_id)
            yield replace(requested, timeout=None)
            approved = result is True or isinstance(result, ToolApproved)
            args = getattr(result, "override_args", None) if approved else None
            reason = None if approved else (getattr(result, "message", None) or _DENIED_MESSAGE)
            yield ev.ApprovalResolved(
                tool_call_id=tool_call_id, approved=approved, args=args, reason=reason, actor=self.decider,
            )

    async def handle_enqueued_messages(self, event: EnqueuedMessagesEvent) -> AsyncIterator[ev.Event]:
        parts = event.parts or [p for m in event.messages for p in getattr(m, "parts", ())]
        for part in parts:
            if (kind := _notice_kind(part)) is not None:
                yield _notice(part, kind)

    async def handle_function_tool_result(self, event: FunctionToolResultEvent) -> AsyncIterator[ev.Event]:
        part = event.part
        metadata = part.metadata if isinstance(part.metadata, dict) else {}
        for artifact in metadata.get(_ARTIFACTS_KEY, []):
            yield self._artifact(artifact, part.tool_call_id)
        origin = metadata.get("origin")
        if isinstance(origin, str) and origin.startswith(_TOOL_BUDGET_REFUSAL):
            yield _capability_reported(
                "tool_budgets.refused", {"tool_name": part.tool_name, "reason": metadata.get("reason")},
                tool_call_id=part.tool_call_id, tool_name=part.tool_name,
            )
        # A denial is already recorded by the ApprovalResolved event that caused it.
        if part.outcome == "denied":
            return
        yield self._tool_result(part)

    def _tool_result(self, part: ToolReturnPart) -> ev.ToolCallResult:
        if part.outcome in ("failed", "retried", "interrupted"):
            return ev.ToolCallResult(tool_call_id=part.tool_call_id, content=part.model_response_str(wrap_if_error=False), is_error=True)
        return ev.ToolCallResult(tool_call_id=part.tool_call_id, content=part.content)

    def _artifact(self, artifact: _ArtifactEvent, tool_call_id: str | None) -> ev.ArtifactPublished:
        return ev.ArtifactPublished(
            artifact_id=artifact.artifact_id, value=artifact.value, kind=artifact.kind, title=artifact.title,
            tool_call_id=artifact.tool_call_id or tool_call_id, metadata=dict(artifact.metadata),
            applied=artifact.applied, actor="agent",
        )

    async def handle_custom_event(self, event: CustomEvent) -> AsyncIterator[ev.Event]:
        if isinstance(event, _ArtifactEvent):
            yield self._artifact(event, event.tool_call_id)
        else:
            yield ev.Custom(name=event.name, value=event.to_payload())

    async def handle_capability_event(self, event: CapabilityEvent) -> AsyncIterator[ev.Event]:
        if isinstance(event, _GuardrailEvent):
            if event in (stashed := _unstreamed.get(self.run_id, [])):
                stashed.remove(event)
            yield _guardrail_fired(event)
        elif isinstance(event, _ModelRequestEvent):
            yield ev.ModelRequestStarted(request_id=event.request_id, model=event.model)
        elif isinstance(event, _CompactionEvent):
            yield _capability_reported("compaction.applied", _event_data(event))
        elif isinstance(event, _UsageEvent):
            timing = {}
            if event.started is not None and event.duration is not None:
                timing["timestamp"] = event.started.timestamp() + event.duration
            yield ev.Usage(**timing,
                model=event.model, input_tokens=event.input_tokens, output_tokens=event.output_tokens,
                cached_tokens=event.cached_tokens, cost_usd=event.cost_usd, duration=event.duration,
                request_id=event.request_id, tool_call_ids=list(event.tool_call_ids), error=event.error,
                finish_reason=event.finish_reason, provider_response_id=event.provider_response_id,
                attempt_of=event.attempt_of,
            )
        else:
            # Matched by kind, e.g. "spend_limits.recorded", so no capability library needs to be imported.
            yield _capability_reported(
                event.kind or type(event).__name__, _event_data(event),
                tool_call_id=event.tool_call_id, tool_name=event.tool_name,
            )


class AgentRunner(param.Parameterized):
    """
    Run a pydantic-ai agent and mirror the run into a ``RunState``.

    Each call to ``run`` adds the prompt as a user message, streams the
    run into the state and keeps the message history so the next call
    continues the conversation. Tool calls that need approval pause
    the run until every pending request is resolved through
    ``RunState.resolve_approval``; the run then continues as the same
    run. Questions asked through pydantic-ai-harness's
    ``AskUser(answerer=None)`` pause it the same way until
    ``RunState.answer_question`` or ``RunState.cancel_question``. Tool
    calls deferred for external execution (``CallDeferred``)
    end the run with ``DeferredToolRequests`` as its output, which
    requires the agent's ``output_type`` to include it; continue with
    ``run(deferred_tool_results=...)``.

    Must be awaited on the event loop that owns the state, e.g. from a
    Panel callback.
    """

    agent = param.Parameter(doc="The pydantic-ai Agent to run.")

    state = param.ClassSelector(class_=RunState, doc="RunState the run is applied to.")

    deps = param.Parameter(default=None, doc="Dependencies passed to every run.")

    messages = param.List(default=[], doc="""
        Message history carried across runs, as pydantic-ai returns it: a
        compaction capability may have dropped or shortened messages in it.""")

    transcript = param.List(default=[], doc="""
        The whole conversation as it was made, with the messages compaction
        dropped or shortened in ``messages`` kept as they were. Assigning
        ``messages`` starts it anew from them.""")

    thread_id = param.String(default=None, allow_None=True, doc="Thread id recorded on each run.")

    raise_errors = param.Boolean(default=False, doc="""
        Whether exceptions raised by a run propagate out of ``run`` after
        the RunError event is applied. When False, ``run`` returns None
        and the exception is available as ``error``. Either way a failed
        run is logged with its traceback and shows as an error message in
        the timeline.""")

    run_kwargs = param.Dict(default={}, doc="Extra keyword arguments passed to ``Agent.run_stream_events``.")

    model = param.Parameter(default=None, doc="""
        The model the next run uses instead of the agent's own: a
        pydantic-ai model string such as ``"openai:gpt-5"`` or a model
        object, or None for the agent's model. It is read when a run
        starts, so changing it never affects a run in progress. A ``model``
        given in ``run_kwargs`` or to ``run``, e.g. a ``Cassette``, takes
        precedence. A run that pauses for an approval keeps its model; one
        continued with ``deferred_tool_results`` is a new call to ``run`` and
        uses the model set by then. ``ModelPicker`` sets it.""")

    approval_policy = param.ClassSelector(class_=ApprovalPolicy, default=None, allow_None=True, doc="""
        Rules deciding which tool calls need approval and who may give
        it. Applies to every tool the agent can call during a run.""")

    can_answer = param.Callable(default=None, allow_None=True, doc="""
        Permission hook ``(request, user) -> bool`` deciding who may answer
        or skip the questions the agent asks. ``RunState.answer_question``
        and ``cancel_question`` refuse others with ``PermissionError``, and
        ``AgentChat`` and ``AgentDrawer`` show them the questions read-only.
        None lets anyone answer.""")

    running = param.Boolean(default=False, constant=True)

    run_id = param.String(default=None, allow_None=True, constant=True, doc="Id of the current or last run.")

    error = param.Parameter(default=None, constant=True, doc="Exception raised by the last run, if any.")

    deferred = param.Parameter(default=None, constant=True, doc="""
        DeferredToolRequests the last run ended with, if any.""")

    def __init__(self, agent=None, state: RunState | None = None, deps: Any = None, **params):
        params["agent"] = agent
        params["state"] = state if state is not None else RunState()
        params["deps"] = deps
        super().__init__(**params)
        self._tool_defs: dict[str, ToolDefinition] = {}
        self._validated: dict[str, dict[str, Any]] = {}
        self._validators: dict[str, Any] = {}
        self._notes: list[str] = []
        self._waiters: dict[str, asyncio.Future[ev.ApprovalResolved]] = {}
        self._early: dict[str, ev.ApprovalResolved] = {}
        self._answer_waiters: dict[str, asyncio.Future[ev.QuestionAnswered]] = {}
        self._early_answers: dict[str, ev.QuestionAnswered] = {}
        self._token: CancellationToken | None = None
        self._own_update = False
        if self.messages and not self.transcript:
            self.transcript = list(self.messages)
        self._capability: _RunCapability | None = None
        self._stream: _PanelEventStream | None = None
        self._matches: dict[str, tuple[Any, bool]] = {}
        self._conversation = _new_id("conv-")
        self._trace_listeners: list[ModelTraceRecorder] = []
        self._unsubscribe = self.state.subscribe(self._on_event)
        self.state._decision_check = self._refusal
        self.state._answer_check = self._answer_refusal
        self.state._grant_check = self._grant_valid

    @param.depends("run_kwargs", watch=True, on_init=True)
    def _check_run_kwargs(self):
        if "run_id" in self.run_kwargs:
            raise ValueError("AgentRunner.run_kwargs cannot hold a run_id, since every run needs its own; pass run_id to run() instead.")

    def _validate_args(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """
        Validate ``args`` for ``tool_name`` the way the tool will, returning
        them as JSON-compatible values with every default filled in.
        """
        validator = self._validators.get(tool_name)
        if validator is None:
            tool_def = self._tool_defs.get(tool_name)
            return _with_defaults(args, tool_def.parameters_json_schema if tool_def else None)
        return to_jsonable_python(validator.validate_python(dict(args)), fallback=str)

    def _refusal(self, request: ApprovalRequest, user: str | None, args: dict[str, Any] | None, approved: bool) -> str | None:
        policy = self.approval_policy
        if policy is None:
            return None
        who = user or "This user"
        if not approved:
            return None if policy.can_approve(request, user) else f"{who} may not decide this {request.tool_name} call."
        final = None
        if args is not None:
            try:
                final = self._validate_args(request.tool_name, args)
            except Exception as e:
                return f"Invalid arguments for {request.tool_name}: {e}"
        return None if policy.can_decide(request, user, final) else f"{who} may not approve this {request.tool_name} call."

    def _grant_valid(self, request: ApprovalRequest) -> bool:
        policy = self.approval_policy
        if policy is None:
            return False
        # Live revalidation may only narrow what the call's own match offered.
        rule, clean = self._matches.get(request.tool_call_id, (None, False))
        if rule is None or not clean or rule not in policy.rules:
            return False
        args = self._validated.get(request.tool_call_id, request.args)
        key = policy.grant_key(request.tool_name, args, self._conversation, tool_def=self._tool_defs.get(request.tool_name))
        return key is not None and key == request.grant

    def _answer_refusal(self, request: QuestionRequest, user: str | None) -> str | None:
        if self.can_answer is None:
            return None
        try:
            permitted = bool(self.can_answer(request, user))
        except Exception:
            permitted = False
        return None if permitted else f"{user or 'This user'} may not answer these questions."

    def _on_event(self, event: ev.Event):
        if isinstance(event, (ev.ArtifactApplied, ev.ArtifactPublished)):
            self._note_artifact_change(event)
            return
        if isinstance(event, ev.QuestionAnswered):
            self._on_answer(event)
            return
        if not isinstance(event, ev.ApprovalResolved):
            return
        # Only the decision the state accepted counts.
        request = self.state.approvals.get(event.tool_call_id)
        if request is None or getattr(request, "_decision", None) is not event:
            return
        if not self._owns(request):
            return
        future = self._waiters.get(event.tool_call_id)
        if future is None:
            # The run may not have reached its approval handler yet.
            self._early.setdefault(event.tool_call_id, event)
        elif not future.done():
            future.set_result(event)

    def _on_answer(self, event: ev.QuestionAnswered):
        request = self.state.questions.get(event.tool_call_id)
        if request is None or getattr(request, "_answer", None) is not event or not self._owns(request):
            return
        future = self._answer_waiters.get(event.tool_call_id)
        if future is None:
            self._early_answers.setdefault(event.tool_call_id, event)
        elif not future.done():
            future.set_result(event)

    def _owns(self, request: ApprovalRequest | QuestionRequest | None) -> bool:
        # Tool-call ids are only unique within a run, so a request another run holds under the same id is not this one's.
        return request is not None and self.running and request.run_id is not None and request.run_id == self.run_id

    async def _wait_for_answer(self, tool_call_id: str) -> ev.QuestionAnswered:
        if tool_call_id in self._early_answers:
            return self._early_answers.pop(tool_call_id)
        future = self._answer_waiters[tool_call_id] = asyncio.get_running_loop().create_future()
        try:
            return await future
        finally:
            self._answer_waiters.pop(tool_call_id, None)

    def _note_artifact_change(self, event: ev.ArtifactApplied | ev.ArtifactPublished):
        # Changes made outside the agent's tools are reported with the next prompt, so the model's view stays current.
        artifact = self.state.artifacts.artifacts.get(event.artifact_id)
        # Titles may come from the model or a tool, so they are quoted and shortened rather than pasted in.
        name = repr(_shorten(event.artifact_id))
        if artifact is not None and artifact.title and artifact.title != event.artifact_id:
            name = f"{_shorten(artifact.title)!r} ({name})"
        if isinstance(event, ev.ArtifactApplied):
            who = f"{_shorten(event.user)!r} " if event.user else "The user "
            self._notes.append(f"{who}applied version {event.version} of the artifact {name}; the app now holds that version.")
        elif artifact is not None and not self._in_current_run(event.run_id):
            held = " and now holds it" if event.applied else ""
            self._notes.append(f"The app published version {len(artifact.versions)} of the artifact {name}{held}.")

    def _in_current_run(self, run_id: str | None) -> bool:
        # Versions the running agent made itself, also in a child run its tools started, are already known to the model.
        if not self.running or run_id is None:
            return False
        seen = set()
        while run_id is not None and run_id not in seen:
            if run_id == self.run_id:
                return True
            seen.add(run_id)
            run = self.state.runs.get(run_id)
            run_id = run.parent_run_id if run is not None else None
        return False

    async def _show_approvals(self, requests: DeferredToolRequests):
        stream = self._stream
        # The stream builds the requests from the DeferredToolRequestsEvent pydantic-ai emits before calling handlers,
        # once the events before it are applied, so each card follows its tool call.
        ids = {call.tool_call_id for call in requests.approvals}
        changed = stream.requests_changed
        try:
            async with changed:
                await asyncio.wait_for(changed.wait_for(lambda: ids <= stream._requested.keys()), _REQUESTS_TIMEOUT)
        except TimeoutError:
            _log.warning("The stream did not report deferred tool calls %s in time; asking about them anyway.", sorted(ids - stream._requested.keys()))
        for call in requests.approvals:
            if call.tool_call_id in stream._shown:
                continue
            requested = stream._requested.get(call.tool_call_id) or stream.approval_request(call, requests.metadata)
            stream._shown.add(call.tool_call_id)
            self.state.apply(requested)

    def _apply_own_decision(self, event: ev.ApprovalResolved | ev.QuestionAnswered):
        # Decisions the run itself made (another handler, the timeout, a dead run) are not a person's, so no approvers check.
        self.state._apply_trusted(event)

    async def _decide(self, call: ToolCallPart) -> ev.ApprovalResolved:
        tool_call_id = call.tool_call_id
        request = self.state.approvals.get(tool_call_id)
        if not self._owns(request):
            # The state did not admit this run's request, e.g. another run waits on the same id: nobody can decide it.
            return ev.ApprovalResolved(
                tool_call_id=tool_call_id, approved=False, reason=_UNADMITTED_MESSAGE, actor="run", run_id=self.run_id,
            )
        timeout = request.timeout
        if timeout is None:
            return await self._wait_for_decision(tool_call_id)
        try:
            return await asyncio.wait_for(self._wait_for_decision(tool_call_id), timeout)
        except TimeoutError:
            reason = f"Nobody decided within {_format_timeout(timeout)}."
            if request.status == "pending":
                self._apply_own_decision(ev.ApprovalResolved(
                    tool_call_id=tool_call_id, approved=False, reason=reason, actor="timeout", run_id=request.run_id,
                ))
            self._early.pop(tool_call_id, None)
            # A person may have decided in the same instant; the decision the state accepted counts.
            decision = getattr(request, "_decision", None)
            return decision or ev.ApprovalResolved(tool_call_id=tool_call_id, approved=False, reason=reason, actor="timeout")

    async def _wait_for_decision(self, tool_call_id: str) -> ev.ApprovalResolved:
        if tool_call_id in self._early:
            return self._early.pop(tool_call_id)
        future = self._waiters[tool_call_id] = asyncio.get_running_loop().create_future()
        try:
            return await future
        finally:
            self._waiters.pop(tool_call_id, None)

    async def run(
        self,
        prompt: str | None = None,
        *,
        deferred_tool_results: DeferredToolResults | None = None,
        **kwargs,
    ) -> Any:
        """
        Run the agent on ``prompt`` and return its output.

        Keyword arguments are passed to ``Agent.run_stream_events``. A
        ``run_id`` given here becomes the id of the run in the state as well
        as in pydantic-ai's messages; by default a new one is generated.
        """
        if self.running:
            raise RuntimeError("AgentRunner is already running; await the current run or cancel it first.")
        self._check_run_kwargs()
        run_id = kwargs.pop("run_id", None) or _new_id("run-")
        with param.edit_constant(self):
            self.param.update(running=True, run_id=run_id, error=None, deferred=None)
        if isinstance(prompt, str) and prompt:
            self.state.add_user_message(prompt, run_id=run_id)
        self._token = CancellationToken()
        stream = _PanelEventStream(
            run_id=run_id, thread_id=self.thread_id, agent_name=self.agent.name,
            input=prompt, user=_session_user(), session_id=_session_id(), conversation_id=self._conversation,
            tool_defs=self._tool_defs, validated_args=self._validated, matches=self._matches,
            approval_policy=self.approval_policy,
        )
        self._stream = stream
        model_prompt = prompt
        if self._notes and isinstance(prompt, str):
            model_prompt = "\n".join(f"[{note}]" for note in self._notes) + "\n\n" + prompt
            self._notes.clear()
        run_kwargs = {**self.run_kwargs, **kwargs, "run_id": run_id}
        if self.model is not None:
            run_kwargs.setdefault("model", self.model)
        capability = self._capability = _RunCapability(runner=self, prior=list(self.messages))
        capabilities = [*run_kwargs.pop("capabilities", []), capability, _QuestionCapability(runner=self)]
        try:
            with _scope(run_id=run_id, actor="agent"):
                async with self.agent.run_stream_events(
                    model_prompt, message_history=self.messages or None, deferred_tool_results=deferred_tool_results,
                    deps=self.deps, capabilities=capabilities, cancellation_token=self._token, **run_kwargs,
                ) as events:
                    async for event in stream.transform_stream(events):
                        self._apply(stream, event)
        except asyncio.CancelledError as e:
            self._close(stream, ev.RunError(run_id=run_id, message="Run cancelled", code="cancelled"))
            self._trace_failure(run_id, capability, e)
            raise
        except Exception as e:
            # Errors raised outside the event stream, e.g. invalid run arguments.
            stream.error = e
            self._close(stream, ev.RunError(run_id=run_id, message=_error_message(e), code=type(e).__name__))
        finally:
            _unstreamed.pop(run_id, None)
            self._token = None
            self._capability = None
            self._stream = None
            self._early.clear()
            self._early_answers.clear()
            with param.edit_constant(self):
                self.running = False
        return self._finish(stream, capability)

    def _apply(self, stream: _PanelEventStream, event: ev.Event):
        if isinstance(event, ev.RunError):
            self._close(stream, event)
            return
        if isinstance(event, ev.ApprovalResolved):
            self._apply_own_decision(event)
            return
        if isinstance(event, ev.RunFinished):
            self._close_questions(stream.run_id, _QUESTION_UNANSWERED)
        self.state.apply(event)

    def _close_questions(self, run_id: str, reason: str):
        for question in list(self.state.questions.values()):
            if question.run_id == run_id and question.status == "pending":
                self._apply_own_decision(ev.QuestionAnswered(
                    tool_call_id=question.tool_call_id, cancelled=True, reason=reason, actor="run", run_id=run_id,
                ))

    def _close(self, stream: _PanelEventStream, error: ev.RunError):
        # Approvals of a dead run can no longer be acted on, so close them before the error.
        for request in list(self.state.pending_approvals):
            if request.run_id == stream.run_id:
                self._apply_own_decision(ev.ApprovalResolved(
                    tool_call_id=request.tool_call_id, approved=False, reason=error.message, actor="run",
                    run_id=stream.run_id,
                ))
        self._close_questions(stream.run_id, error.message)
        request = self._capability.failed_request() if self._capability is not None else None
        if request is not None and request["request_id"] in self.state.model_calls:
            self.state.apply(ev.Usage(
                model=request["model"], duration=request["duration"], request_id=request["request_id"],
                error=error.message, run_id=stream.run_id,
            ))
        for event in _unstreamed.pop(stream.run_id, []):
            self.state.apply(stream._stamp(_guardrail_fired(event)))
        self.state.apply(error)

    def _trace(self, messages: list[Any]):
        for listener in self._trace_listeners:
            listener._messages(messages)

    def _trace_failure(self, run_id: str, capability: _RunCapability, error: BaseException):
        # The messages of a failed run stay out of the conversation, but the trace keeps what was sent.
        self._trace(capability.messages)
        request = capability.failed_request()
        for listener in self._trace_listeners:
            listener._run_failed(run_id, error, request)
        self._trace(self.messages)

    def _finish(self, stream: _PanelEventStream, capability: _RunCapability) -> Any:
        result: AgentRunResult | None = stream._result
        if stream.cancelled is not None:
            self._keep(capability, stream.cancelled.all_messages())
            capability.stamp_interrupted(self.messages)
        elif result is not None:
            self._keep(capability, result.all_messages())
        with param.edit_constant(self):
            self.error = stream.error
            if result is not None and isinstance(result.output, DeferredToolRequests):
                self.deferred = result.output
        if stream.cancelled is not None or result is not None:
            self._trace(self.messages)
        elif stream.error is not None:
            self._trace_failure(stream.run_id, capability, stream.error)
        if stream.error is not None:
            if not isinstance(stream.error, RunCancelled):
                _log.error("Agent run %s failed", stream.run_id, exc_info=stream.error)
            if self.raise_errors:
                raise stream.error
            return None
        return result.output if result is not None else None

    def _keep(self, capability: _RunCapability, messages: list[Any]):
        # The next run continues from the history as compaction left it, as compaction expects; the
        # transcript keeps what was actually said.
        messages = list(messages)
        transcript = [*self.transcript, *capability.run_messages(messages)]
        self._own_update = True
        try:
            self.param.update(messages=messages, transcript=transcript)
        finally:
            self._own_update = False

    @param.depends("messages", watch=True)
    def _restart_transcript(self):
        # History assigned from outside, e.g. restored with load_messages or cleared, starts the transcript anew.
        # It is another conversation, so what was approved for the chat ends.
        if not getattr(self, "_own_update", False):
            self.transcript = list(self.messages)
            self._conversation = _new_id("conv-")

    def unavailable_reason(self, model: Any) -> str | None:
        """
        Why ``model`` cannot be used, or None if it can.

        A model string is resolved the way pydantic-ai resolves it when a
        run starts, which fails when the provider's package or API key is
        missing or the model is unknown. A missing key is named in a short
        sentence, e.g. "Set OPENAI_API_KEY to use this model"; otherwise
        the reason is the error's first line without an installation hint
        after a dash. It never holds a key's value; the full error is
        logged at debug level.
        Model objects are assumed usable.
        """
        if not isinstance(model, str):
            return None
        from pydantic_ai.models import infer_model

        try:
            infer_model(model)
        except Exception as e:
            return _reason(e)
        return None

    def cancel(self):
        """Cancel the current run; it ends with a RunError coded ``cancelled``."""
        if self._token is not None:
            self._token.cancel()

    def clear(self):
        """
        Forget the message history so the next run starts a new
        conversation, which ends what was approved for the chat.
        """
        self.messages = []
        self._conversation = _new_id("conv-")

    def close(self):
        self.cancel()
        self._unsubscribe()
