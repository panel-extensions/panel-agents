"""
Reactive state of agent runs, built by applying normalized events.

Components bind to the parameterized objects defined here and never
see framework-specific objects. Because the state is derived purely
from events, replaying a recording reproduces the same state.
"""

from __future__ import annotations

import copy
import inspect
import threading
import time
import unicodedata
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import param
from pydantic_core import from_json

from . import events as ev
from .artifacts import Artifact, ArtifactStore, ArtifactVersion
from .artifacts.model import root_run_id
from .context import _current_scope, _scope


def _new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def _session_user() -> str | None:
    import panel as pn
    return pn.state.user


def _session_id() -> str | None:
    import panel as pn
    context = getattr(pn.state.curdoc, "session_context", None)
    return getattr(context, "id", None)


_OnApply = Callable[[Artifact, ArtifactVersion], Any]


def _parse_partial_json(text: str) -> dict[str, Any]:
    if not text:
        return {}
    try:
        value = from_json(text, allow_partial="trailing-strings")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


class MessageState(param.Parameterized):

    message_id = param.String(constant=True)

    role = param.Selector(default="assistant", objects=["assistant", "user", "system", "developer"])

    kind = param.Selector(default="text", objects=["text", "thinking", "error"], doc="""
        ``error`` messages report a failed run; their content is the error message.""")

    content = param.String(default="")

    finished = param.Boolean(default=False)

    run_id = param.String(default=None, allow_None=True)

    created_at = param.Number(default=None, allow_None=True)


class ApprovalRequest(param.Parameterized):

    tool_call_id = param.String(constant=True)

    tool_name = param.String(constant=True)

    args = param.Dict(default={}, doc="Arguments the agent proposed.")

    schema = param.Dict(default=None, allow_None=True, doc="JSON schema of the tool arguments.")

    description = param.String(default=None, allow_None=True)

    flagged = param.String(default=None, allow_None=True, doc="""
        Why the call needs approval, when a guardrail flagged it.""")

    status = param.Selector(default="pending", objects=["pending", "approved", "denied"])

    final_args = param.Dict(default=None, allow_None=True, doc="Arguments after user edits, if approved.")

    reason = param.String(default=None, allow_None=True)

    user = param.String(default=None, allow_None=True)

    actor = param.String(default=None, allow_None=True, doc="""
        What decided the call when no person did, e.g. "ApprovalReviewer",
        or "timeout" when nobody answered in time.""")

    timeout = param.Number(default=None, allow_None=True, doc="""
        Seconds after which the call is denied if nobody has decided it.""")

    requested_at = param.Number(default=None, allow_None=True)

    resolved_at = param.Number(default=None, allow_None=True)

    run_id = param.String(default=None, allow_None=True)

    labels = param.Dict(default=None, allow_None=True, doc="""
        Wording of the decision actions, e.g. {"approve": "Approve", "deny": "Remove"},
        overriding the approval components' own labels.""")

    grant = param.String(default=None, allow_None=True, doc="""
        What approving the call for the rest of the conversation grants,
        see ``ApprovalPolicy.grant_key``; None when it cannot be.""")

    for_chat = param.Boolean(default=False, doc="""
        Whether the approval also covers later calls of the tool in this chat.""")

    @property
    def allow_for_chat(self) -> bool:
        """Whether the call may be approved for the rest of the conversation."""
        return self.grant is not None

    @property
    def edited(self) -> bool:
        return self.final_args is not None and self.final_args != self.args


_MAX_ANSWER_LENGTH = 2000


def _check_text(text: str, what: str) -> str:
    # The asking tool rejects control and invisible formatting characters; a typed tab or CRLF is not worth failing over.
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ").strip()
    if not text:
        raise ValueError(f"The {what} is empty.")
    if len(text) > _MAX_ANSWER_LENGTH:
        raise ValueError(f"The {what} is longer than {_MAX_ANSWER_LENGTH} characters.")
    if not all(c.isprintable() or c == "\n" or unicodedata.category(c) == "Zs" for c in text):
        raise ValueError(f"The {what} contains control characters or invisible formatting.")
    return text


class QuestionRequest(param.Parameterized):
    """
    Clarifying questions the agent put to the person, answered through
    ``RunState.answer_question`` or declined through ``RunState.cancel_question``.
    """

    tool_call_id = param.String(constant=True)

    tool_name = param.String(default=None, allow_None=True, constant=True)

    request_id = param.String(default=None, allow_None=True, constant=True)

    questions = param.List(default=[], doc="""
        Each a dict with a ``header``, the ``question`` text, ``options``
        (dicts with a ``label`` and an optional ``description``) and
        ``multi_select``. Model output: show it as plain text.""")

    status = param.Selector(default="pending", objects=["pending", "answered", "cancelled"])

    answerable = param.Boolean(default=True, doc="""
        Whether the run waits for the person's answer. False for questions an
        answerer of the run's own answers, which the UI shows read-only.""")

    answers = param.List(default=[], doc="""
        One dict per question once answered: its ``header`` with the picked
        labels in ``selected`` or a typed ``custom_answer``.""")

    reason = param.String(default=None, allow_None=True, doc="Why the questions went unanswered, if they did.")

    user = param.String(default=None, allow_None=True)

    actor = param.String(default=None, allow_None=True, doc="""
        Who answered when no person did through the UI, e.g. ``"answerer"``.""")

    requested_at = param.Number(default=None, allow_None=True)

    resolved_at = param.Number(default=None, allow_None=True)

    run_id = param.String(default=None, allow_None=True)

    def answer_for(self, header: str) -> list[str]:
        """The picked labels or typed answer for the question ``header``, empty while unanswered."""
        for answer in self.answers:
            if answer.get("header") == header:
                custom = answer.get("custom_answer")
                return [custom] if custom is not None else list(answer.get("selected") or [])
        return []

    def check(self, answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        ``answers`` normalized to one dict per question, in question order,
        or ``ValueError`` saying what does not fit the questions.
        """
        by_header = {}
        for answer in answers:
            header = answer.get("header")
            if header in by_header:
                raise ValueError(f"The question {header!r} is answered twice.")
            by_header[header] = answer
        checked = []
        for question in self.questions:
            header = question.get("header")
            title = question.get("header") or question.get("question") or "question"
            answer = by_header.pop(header, None)
            if answer is None:
                raise ValueError(f"Answer {title!r} first.")
            custom = answer.get("custom_answer")
            selected = list(answer.get("selected") or [])
            options = [o.get("label") for o in question.get("options") or []]
            if custom is not None:
                if selected:
                    raise ValueError(f"Pick options or type an answer for {title!r}, not both.")
                checked.append({"header": header, "selected": [], "custom_answer": _check_text(str(custom), "answer")})
                continue
            if not options:
                raise ValueError(f"Type an answer for {title!r}.")
            if not selected:
                raise ValueError(f"Answer {title!r} first.")
            if unknown := [s for s in selected if s not in options]:
                raise ValueError(f"{title!r} offers no option {unknown[0]!r}.")
            if len(set(selected)) != len(selected):
                raise ValueError(f"An option of {title!r} is picked twice.")
            if len(selected) > 1 and not question.get("multi_select"):
                raise ValueError(f"Pick one option for {title!r}.")
            checked.append({"header": header, "selected": selected, "custom_answer": None})
        if by_header:
            raise ValueError(f"There is no question {next(iter(by_header))!r}.")
        return checked


class ToolCallState(param.Parameterized):

    tool_call_id = param.String(constant=True)

    tool_name = param.String(default="")

    status = param.Selector(
        default="pending",
        objects=["pending", "awaiting_approval", "awaiting_answer", "running", "success", "failed", "denied", "not_run"],
        doc="""
        pending: arguments are still streaming.
        awaiting_approval: the call is blocked on a human decision.
        awaiting_answer: the call asked the person questions and waits for the answers.
        running: arguments are complete and the tool is executing.
        success / failed: the tool returned or raised.
        denied: a human rejected the call.
        not_run: the run ended while the arguments were still streaming.""",
    )

    args_text = param.String(default="", doc="Raw JSON-encoded arguments as streamed.")

    args = param.Dict(default={}, doc="Best-effort parse of the (possibly partial) arguments.")

    result = param.Parameter(default=None)

    error = param.String(default=None, allow_None=True)

    approval = param.ClassSelector(class_=ApprovalRequest, default=None, allow_None=True)

    question = param.ClassSelector(class_=QuestionRequest, default=None, allow_None=True)

    started_at = param.Number(default=None, allow_None=True)

    ended_at = param.Number(default=None, allow_None=True)

    run_id = param.String(default=None, allow_None=True)

    parent_message_id = param.String(default=None, allow_None=True)

    @property
    def duration(self) -> float | None:
        if self.started_at is None or self.ended_at is None:
            return None
        return self.ended_at - self.started_at


class ModelCallState(param.Parameterized):
    """One request to the model and its response."""

    request_id = param.String(constant=True)

    model = param.String(default=None, allow_None=True)

    status = param.Selector(default="running", objects=["running", "success", "failed"])

    input_tokens = param.Integer(default=0, doc="Input tokens, including those read from the cache.")

    output_tokens = param.Integer(default=0)

    cached_tokens = param.Integer(default=0, doc="Input tokens read from the provider's cache.")

    cost_usd = param.Number(default=None, allow_None=True)

    tool_call_ids = param.List(default=[], item_type=str, doc="The tool calls the response issued.")

    error = param.String(default=None, allow_None=True)

    finish_reason = param.String(default=None, allow_None=True)

    provider_response_id = param.String(default=None, allow_None=True)

    attempts = param.List(default=[], item_type=ev.Usage, doc="""
        Failed attempts at this request that a retry or fallback
        recovered from, as their ``Usage`` events.""")

    started_at = param.Number(default=None, allow_None=True)

    ended_at = param.Number(default=None, allow_None=True)

    elapsed = param.Number(default=None, allow_None=True, doc="""
        Seconds the request took as the adapter measured it, if known.""")

    run_id = param.String(default=None, allow_None=True)

    @property
    def duration(self) -> float | None:
        if self.elapsed is not None:
            return self.elapsed
        if self.started_at is None or self.ended_at is None:
            return None
        return self.ended_at - self.started_at


class RunInfo(param.Parameterized):

    run_id = param.String(constant=True)

    parent_run_id = param.String(default=None, allow_None=True)

    thread_id = param.String(default=None, allow_None=True)

    agent_name = param.String(default=None, allow_None=True)

    input = param.Parameter(default=None)

    user = param.String(default=None, allow_None=True, doc="Who asked for the run, when the app knows.")

    session_id = param.String(default=None, allow_None=True, doc="""
        The browser session that asked for the run, which tells apart the
        people using an app nobody signs in to.""")

    result = param.Parameter(default=None)

    status = param.Selector(default="running", objects=["running", "finished", "error", "cancelled"], doc="""
        ``cancelled`` runs were stopped on purpose, e.g. by the user; ``error``
        holds the reason given, as for a failed run.""")

    error = param.String(default=None, allow_None=True)

    started_at = param.Number(default=None, allow_None=True)

    ended_at = param.Number(default=None, allow_None=True)

    steps = param.List(default=[], doc="Names of steps in the order they started.")

    usage = param.List(default=[], item_type=ev.Usage)

    guardrails = param.List(default=[], item_type=ev.GuardrailFired)

    capabilities = param.List(default=[], item_type=ev.CapabilityReported, doc="""
        What the agent's capabilities reported during the run, e.g. the
        context usage measured or a tool call its budget refused.""")

    notices = param.List(default=[], item_type=ev.NoticeInjected, doc="""
        Messages capabilities added to the conversation for the model,
        e.g. loop nudges and near-limit warnings.""")

    @property
    def notes(self) -> list[ev.CapabilityReported | ev.NoticeInjected]:
        """The capability reports and notices a person should see, oldest first; ``debug`` ones are left out."""
        return _notes([self])

    @property
    def context_usage(self) -> ev.CapabilityReported | None:
        """The run's last context usage measurement, if a capability reported one."""
        return next((c for c in reversed(self.capabilities) if c.kind == _CONTEXT_KIND), None)

    @property
    def input_tokens(self) -> int:
        return sum(u.input_tokens for u in self.usage)

    @property
    def output_tokens(self) -> int:
        return sum(u.output_tokens for u in self.usage)

    @property
    def cached_tokens(self) -> int:
        return sum(u.cached_tokens for u in self.usage)

    @property
    def requests(self) -> int:
        """
        Number of model requests, failed ones and retried attempts
        included, as reported by ``Usage`` events. A request cut off by a
        ``RunError`` without a ``Usage`` of its own is not counted;
        ``AgentRunner`` always reports one.
        """
        return len(self.usage)

    @property
    def model_duration(self) -> float | None:
        """Seconds spent waiting for the model, summed over the requests that report a duration."""
        durations = [u.duration for u in self.usage if u.duration is not None]
        return sum(durations) if durations else None

    @property
    def models(self) -> list[str]:
        """The models the run requested, in order of first use."""
        return list(dict.fromkeys(u.model for u in self.usage if u.model))

    @property
    def cost_usd(self) -> float | None:
        costs = [u.cost_usd for u in self.usage if u.cost_usd is not None]
        return sum(costs) if costs else None

    @property
    def duration(self) -> float | None:
        if self.started_at is None or self.ended_at is None:
            return None
        return self.ended_at - self.started_at


@dataclass(frozen=True)
class SpanError:
    """Something that went wrong in a run: what failed, its message and the item it belongs to."""

    kind: str
    message: str
    item: Any = None


class _UsageTotals:
    """Usage totals over ``runs``, the first of which is the run whose wall time counts."""

    runs: tuple[RunInfo, ...]

    @property
    def usage(self) -> tuple[ev.Usage, ...]:
        return tuple(u for run in self.runs for u in run.usage)

    @property
    def requests(self) -> int:
        """Model requests, failed ones and retried attempts included."""
        return len(self.usage)

    @property
    def input_tokens(self) -> int:
        return sum(u.input_tokens for u in self.usage)

    @property
    def output_tokens(self) -> int:
        return sum(u.output_tokens for u in self.usage)

    @property
    def cached_tokens(self) -> int:
        return sum(u.cached_tokens for u in self.usage)

    @property
    def cached_share(self) -> float | None:
        """The share of input tokens read from the provider's cache, or None without input tokens."""
        return self.cached_tokens / self.input_tokens if self.input_tokens else None

    @property
    def cost_usd(self) -> float | None:
        costs = [u.cost_usd for u in self.usage if u.cost_usd is not None]
        return sum(costs) if costs else None

    @property
    def model_duration(self) -> float | None:
        durations = [u.duration for u in self.usage if u.duration is not None]
        return sum(durations) if durations else None

    @property
    def models(self) -> list[str]:
        return list(dict.fromkeys(u.model for u in self.usage if u.model))

    @property
    def duration(self) -> float | None:
        return self.runs[0].duration if self.runs else None


@dataclass(frozen=True)
class _RunTreeTotals(_UsageTotals):
    runs: tuple[RunInfo, ...]


@dataclass(frozen=True)
class RunSpan(_UsageTotals):
    """
    Everything one run did, read from a ``RunState`` by ``RunState.span``:
    the question, the model requests with the tool calls each issued, the
    agent's messages, the artifact versions published and what failed.
    Child runs count as part of the run, as for ``RunState.undo_run``, and
    the totals (``requests``, ``input_tokens``, ``output_tokens``,
    ``cached_tokens``, ``cached_share``, ``cost_usd``, ``model_duration``,
    ``models``) cover them too; ``duration`` is the run's wall time.

    A snapshot: the entities in it are the state's live objects, but the
    lists are not updated as the run goes on; call ``span`` again.
    """

    run: RunInfo
    runs: tuple[RunInfo, ...]
    question: str | None
    steps: tuple[tuple[Any, int], ...]
    messages: tuple[MessageState, ...]
    model_calls: tuple[ModelCallState, ...]
    tool_calls: tuple[ToolCallState, ...]
    published: tuple[tuple[Artifact, ArtifactVersion], ...]
    errors: tuple[SpanError, ...]
    questions: tuple[QuestionRequest, ...] = ()
    """The questions the run put to the person, with their answers."""
    notes: tuple[ev.CapabilityReported | ev.NoticeInjected, ...] = ()
    """What capabilities reported or told the model, oldest first, without ``debug`` ones."""

    @property
    def run_id(self) -> str:
        return self.run.run_id

    @property
    def context_usage(self) -> ev.CapabilityReported | None:
        """The last context usage measurement of the run or its child runs."""
        return _latest_context(self.runs)


_CONTEXT_KIND = "report_context_usage.measured"


def _latest_context(runs: Iterable[RunInfo]) -> ev.CapabilityReported | None:
    measured = [c for r in runs if (c := r.context_usage) is not None]
    return max(measured, key=lambda c: c.timestamp) if measured else None


def _notes(runs: Iterable[RunInfo]) -> list[ev.CapabilityReported | ev.NoticeInjected]:
    notes = [n for r in runs for n in (*r.capabilities, *r.notices) if n.severity != "debug"]
    return sorted(notes, key=lambda n: n.timestamp)


def _span_errors(runs: Iterable[RunInfo], model_calls: Iterable[ModelCallState], tool_calls: Iterable[ToolCallState]) -> tuple[SpanError, ...]:
    errors = []
    for r in runs:
        if r.status == "error":
            errors.append(SpanError("run", r.error or "The run failed.", r))
        elif r.status == "cancelled":
            errors.append(SpanError("cancelled", r.error or "The run was cancelled.", r))
        errors += [SpanError("guardrail", g.message or g.name, g) for g in r.guardrails if g.severity == "block"]
        errors += [SpanError("capability", c.summary or c.kind, c) for c in r.capabilities if c.severity == "block"]
    for call in model_calls:
        errors += [SpanError("attempt", a.error or "The request failed.", call) for a in call.attempts]
        if call.status == "failed":
            errors.append(SpanError("model_call", call.error or "The request failed.", call))
    errors += [SpanError("tool_call", c.error or "The call failed.", c) for c in tool_calls if c.status == "failed"]
    return tuple(errors)


def _nest_steps(items: Iterable[Any]) -> list[tuple[Any, int]]:
    """
    Model requests, tool calls and assistant messages with their depth: a
    tool call sits under the model request that issued it (depth 1), or,
    when requests do not name their tool calls as in older recordings,
    under the request of its own run before it. User messages and thinking
    are left out.
    """
    items = list(items)
    issued = {t: m for m in items if isinstance(m, ModelCallState) for t in m.tool_call_ids}
    children: dict[int, list[ToolCallState]] = {}
    order: list[Any] = []
    current: dict[str | None, ModelCallState] = {}
    for item in items:
        if isinstance(item, ModelCallState):
            current[item.run_id] = item
            order.append(item)
        elif isinstance(item, ToolCallState):
            parent = issued.get(item.tool_call_id) or current.get(item.run_id)
            if parent is None:
                order.append(item)
            else:
                children.setdefault(id(parent), []).append(item)
        elif isinstance(item, MessageState) and item.role != "user" and item.kind in ("text", "error"):
            order.append(item)
    rows = []
    for item in order:
        rows.append((item, 0))
        rows += [(child, 1) for child in children.get(id(item), [])]
    return rows


_DELTA_EVENTS = (ev.TextMessageContent, ev.ThinkingContent, ev.ToolCallArgs)
_DECISION_EVENTS = (ev.ApprovalRequested, ev.ApprovalResolved, ev.QuestionAnswered)


class RunState(param.Parameterized):
    """
    Reactive store for one session's agent runs.

    Adapters call ``apply`` with normalized events; components watch
    the parameters and the per-entity parameterized objects. All
    methods must be called from the session's event loop.
    """

    items = param.List(default=[], doc="""
        Messages, model calls and tool calls in the order they started,
        the timeline a chat view renders.""")

    model_calls = param.Dict(default={}, doc="Mapping of request id to ModelCallState.")

    messages = param.Dict(default={}, doc="Mapping of message id to MessageState.")

    tool_calls = param.Dict(default={}, doc="Mapping of tool call id to ToolCallState.")

    runs = param.Dict(default={}, doc="Mapping of run id to RunInfo.")

    approvals = param.Dict(default={}, doc="Mapping of tool call id to ApprovalRequest.")

    pending_approvals = param.List(default=[], item_type=ApprovalRequest)

    questions = param.Dict(default={}, doc="Mapping of tool call id to QuestionRequest.")

    pending_questions = param.List(default=[], item_type=QuestionRequest)

    decided_by = param.Selector(default="requester", objects=["requester", "anyone"], doc="""
        Who may decide the approvals and answer the questions a run waits
        on, on top of the approval policy and the ``can_approve`` and
        ``can_answer`` hooks. ``"requester"``: only the person who asked
        for the run (``RunInfo.user``), compared exactly. A run nobody
        signed in for is decided only by a user nobody signed in as, from
        the browser session that started it when that is known, so people
        sharing an app without sign-in cannot decide each other's runs. ``"anyone"`` delegates
        the decision to the policy and hooks alone, e.g. where admins
        approve the calls of others' runs or app code decides for them.
        A runner attached to the state applies the same checks to decision
        events applied directly.""")

    conversation_id = param.String(default=None, allow_None=True, doc="""
        The conversation the latest run continued (``RunStarted.conversation_id``).""")

    generation = param.Integer(default=0, constant=True, doc="""
        Counts the calls to ``reset``, which starts another conversation: what
        waited for the one before, such as queued follow-ups, watches it and is dropped.""")

    chat_grants = param.List(default=[], item_type=str, doc="""
        What was approved for the rest of the conversation, as
        ``ApprovalRequest.grant`` keys: calls falling under the same rule
        in the same conversation need no approval. Derived from the
        ``ApprovalResolved`` events with ``for_chat`` and dropped when a
        run starts another conversation.""")

    agent_state = param.Dict(default={}, doc="Shared state synchronized with the agent.")

    artifacts = param.ClassSelector(class_=ArtifactStore)

    running = param.Boolean(default=False, doc="Whether any top-level run is in progress.")

    flush_interval = param.Number(default=0.05, bounds=(0, None), doc="""
        Minimum seconds between UI updates while streaming deltas.
        Deltas arriving faster are coalesced. Zero disables coalescing.""")

    max_events = param.Integer(default=None, allow_None=True, bounds=(1, None), doc="""
        Number of the latest events ``events`` keeps in memory, or None to
        keep them all. A long session's events otherwise grow without
        limit. Dropping events does not change the state, but ``events``
        then no longer replays to it, so keep the full log with a
        ``Recorder`` (or ``HistoryRecorder``) attached from the start.""")

    def __init__(self, **params):
        params.setdefault("artifacts", ArtifactStore())
        super().__init__(**params)
        self._events: deque[ev.Event] = deque(maxlen=self.max_events)
        self._dropped = 0
        self._subscribers: list[Callable[[ev.Event], Any]] = []
        self._buffers: dict[tuple[type, str], list[str]] = {}
        self._last_flush = 0.0
        # Set by an adapter enforcing an approval policy: (request, user, args, approved) -> refusal message or None.
        self._decision_check: Callable[[ApprovalRequest, str | None, dict[str, Any] | None, bool], str | None] | None = None
        self._answer_check: Callable[[QuestionRequest, str | None], str | None] | None = None
        # Set by a live runner: whether a grant still matches the policy, the validated arguments and the conversation.
        self._grant_check: Callable[[ApprovalRequest], bool] | None = None
        # The one decision event the runner itself is applying, which no person's checks apply to.
        self._trusted: ev.Event | None = None
        self._decision_lock = threading.Lock()
        # Per run, the last item before the response now streaming: where a Usage event without a ModelRequestStarted places its call.
        self._response_marks: dict[str | None, Any] = {}

    @classmethod
    def from_events(cls, events: Iterable[ev.Event], **params) -> RunState:
        params.setdefault("flush_interval", 0)
        state = cls(**params)
        state.apply_many(events)
        return state

    @property
    def events(self) -> list[ev.Event]:
        """The applied events, or the latest ``max_events`` of them."""
        return list(self._events)

    @property
    def context_usage(self) -> ev.CapabilityReported | None:
        """The session's latest context usage measurement, from any run."""
        return _latest_context(self.runs.values())

    @property
    def dropped_events(self) -> int:
        """
        How many of the earliest events ``max_events`` dropped since the
        state was created or reset; while it is above zero, ``events`` does
        not replay to this state.
        """
        return self._dropped

    @param.depends("max_events", watch=True)
    def _resize_events(self):
        events = self._events
        self._events = deque(events, maxlen=self.max_events)
        self._dropped += len(events) - len(self._events)

    def subscribe(self, callback: Callable[[ev.Event], Any]) -> Callable[[], None]:
        """Call ``callback`` with every applied event; returns an unsubscribe function."""
        self._subscribers.append(callback)
        return lambda: self._subscribers.remove(callback)

    def reset(self):
        # Announced first, so nothing waiting for the old conversation is sent once ``running`` drops below.
        with param.edit_constant(self):
            self.generation += 1
        self._events.clear()
        self._dropped = 0
        self._buffers.clear()
        self._response_marks.clear()
        self.artifacts = ArtifactStore()
        self.param.update(
            items=[], messages={}, tool_calls={}, model_calls={}, runs={}, approvals={},
            pending_approvals=[], questions={}, pending_questions=[], conversation_id=None, chat_grants=[], agent_state={}, running=False,
        )

    def apply_many(self, events: Iterable[ev.Event], notify: bool = True):
        """
        Apply events in order. With ``notify=False`` subscribers such as a
        ``Recorder`` or an ``AgentRunner`` are not called, e.g. when
        restoring events that are already stored.
        """
        for event in events:
            self.apply(event, notify=notify)
        self.flush()

    def apply(self, event: ev.Event, notify: bool = True):
        # A decision the state refuses is neither logged nor published, so a recording replays to the live state.
        if isinstance(event, _DECISION_EVENTS) and not self._admits(event):
            return
        if isinstance(event, ev.RunStarted) and event.parent_run_id is None and event.user is None and event.session_id is None:
            # Producers that do not say who asked get the session applying the run, so anonymous runs are not
            # decidable from every session; it is written to the event so a recording replays the same requester.
            event.user, event.session_id = _session_user(), _session_id()
        events = self._events
        if events.maxlen is not None and len(events) == events.maxlen:
            self._dropped += 1
        events.append(event)
        if isinstance(event, _DELTA_EVENTS):
            key = (type(event), event.tool_call_id if isinstance(event, ev.ToolCallArgs) else event.message_id)
            self._buffers.setdefault(key, []).append(event.delta)
            now = time.monotonic()
            if self.flush_interval == 0 or now - self._last_flush >= self.flush_interval:
                self.flush()
        else:
            self.flush()
            handler = getattr(self, f"_on_{event.type.lower()}", None)
            if handler is not None:
                handler(event)
        if notify:
            for callback in list(self._subscribers):
                callback(event)

    def flush(self):
        """Apply all buffered streaming deltas."""
        self._last_flush = time.monotonic()
        buffers, self._buffers = self._buffers, {}
        for (event_type, key), chunks in buffers.items():
            delta = "".join(chunks)
            if event_type is ev.ToolCallArgs:
                call = self.tool_calls.get(key)
                if call is not None:
                    text = call.args_text + delta
                    call.param.update(args_text=text, args=_parse_partial_json(text))
            else:
                message = self.messages.get(key)
                if message is not None:
                    message.content += delta

    # Convenience API for UIs

    def add_user_message(self, content: str, run_id: str | None = None) -> str:
        message_id = _new_id("msg-")
        self.apply(ev.TextMessageStart(message_id=message_id, role="user", run_id=run_id))
        self.apply(ev.TextMessageContent(message_id=message_id, delta=content, run_id=run_id))
        self.apply(ev.TextMessageEnd(message_id=message_id, run_id=run_id))
        return message_id

    def resolve_approval(
        self,
        tool_call_id: str,
        approved: bool,
        args: dict[str, Any] | None = None,
        reason: str | None = None,
        user: str | None = None,
        for_chat: bool = False,
    ):
        """
        Approve or deny a pending tool call, optionally with edited ``args``.
        ``for_chat`` approves later calls of the tool in this chat as well,
        which only a request with ``allow_for_chat`` permits.

        Raises ``ValueError`` if the request was already decided, the
        edited arguments are not valid for the tool or ``for_chat`` is not
        permitted, and ``PermissionError`` if the runner's approval policy
        does not allow ``user`` to make this decision.
        """
        with self._decision_lock:
            request = self.approvals[tool_call_id]
            if request.status != "pending":
                raise ValueError(f"The approval for {tool_call_id!r} was already {request.status}.")
            if refusal := self.requester_refusal(request, user):
                raise PermissionError(refusal)
            if for_chat and not self._grantable(request, approved, args):
                raise ValueError(f"This {request.tool_name} call cannot be approved for the rest of the chat.")
            check = self._decision_check
            if check is not None and (refusal := check(request, user, args if approved else None, approved)):
                raise (ValueError if refusal.startswith("Invalid") else PermissionError)(refusal)
            self.apply(ev.ApprovalResolved(
                tool_call_id=tool_call_id, approved=approved, args=args,
                reason=reason, user=user, run_id=request.run_id, for_chat=for_chat,
            ))

    def _admits(self, event: ev.Event) -> bool:
        """
        Whether a decision event may change the state: it is for a pending
        request of its run and, unless the runner made it or no runner
        checks this state (e.g. replaying a recording, whose decisions were
        accepted when made), the person it names may make it.
        """
        if isinstance(event, ev.ApprovalRequested):
            existing = self.approvals.get(event.tool_call_id)
            return existing is None or existing.status != "pending"
        is_approval = isinstance(event, ev.ApprovalResolved)
        request = (self.approvals if is_approval else self.questions).get(event.tool_call_id)
        if request is None or request.status != "pending":
            return False
        if event.run_id is not None and event.run_id != request.run_id:
            return False
        if is_approval:
            if event.for_chat and not self._grantable(request, event.approved, event.args):
                return False
        elif not event.cancelled:
            try:
                request.check(event.answers)
            except ValueError:
                return False
        if event is self._trusted or (self._decision_check is None and self._answer_check is None):
            return True
        # Tool-call ids are only unique within a run, so a live decision must name the run it decides for.
        if request.run_id is not None and event.run_id != request.run_id:
            return False
        if self.requester_refusal(request, event.user):
            return False
        if is_approval:
            check = self._decision_check
            return check is None or not check(request, event.user, event.args if event.approved else None, event.approved)
        if not request.answerable:
            return False
        check = self._answer_check
        return check is None or not check(request, event.user)

    def _apply_trusted(self, event: ev.ApprovalResolved | ev.QuestionAnswered):
        """Apply a decision the run itself made, e.g. on a timeout, which no person's checks apply to."""
        previous, self._trusted = self._trusted, event
        try:
            self.apply(event)
        finally:
            self._trusted = previous

    def _grantable(self, request: ApprovalRequest, approved: bool, args: dict[str, Any] | None) -> bool:
        if not (approved and request.grant is not None and (args is None or args == request.args)):
            return False
        check = self._grant_check
        return check is None or check(request)

    def requester(self, run_id: str | None) -> str | None:
        """Who asked for the top-level run that ``run_id`` belongs to, when the app recorded it."""
        run = self.runs.get(root_run_id(self.runs, run_id))
        return run.user if run is not None else None

    def requester_refusal(self, request: ApprovalRequest | QuestionRequest, user: str | None) -> str | None:
        """Why ``user`` may not decide ``request`` under ``decided_by``, or None when they may."""
        if self.decided_by == "anyone":
            return None
        run = self.runs.get(root_run_id(self.runs, request.run_id))
        requester = run.user if run is not None else None
        if requester is not None:
            return None if requester == user else f"Waiting for {requester}"
        if user is not None:
            return "Nobody signed in asked for this run, so only an anonymous user can decide it."
        # An unknown session never matches a served one; only outside a server (a script, a test) are both unknown.
        if (run.session_id if run is not None else None) != _session_id():
            return "Waiting for the person who asked"
        return None

    def answer_question(self, tool_call_id: str, answers: list[dict[str, Any]], user: str | None = None):
        """
        Answer the pending questions of ``tool_call_id``: one dict per
        question with its ``header`` and either the picked option labels in
        ``selected`` or a typed answer in ``custom_answer``.

        Raises ``ValueError`` if the questions were already answered or
        declined, the run does not wait for the person's answer, or the
        answers do not fit them, and ``PermissionError`` if the runner's
        ``can_answer`` hook does not allow ``user`` to answer.
        """
        with self._decision_lock:
            request = self._answerable(tool_call_id, user)
            self.apply(ev.QuestionAnswered(
                tool_call_id=tool_call_id, answers=request.check(answers), user=user, run_id=request.run_id,
            ))

    def cancel_question(self, tool_call_id: str, reason: str | None = None, user: str | None = None):
        """
        Decline to answer the pending questions of ``tool_call_id``; the
        agent is told the person declined. Raises as ``answer_question`` does.
        """
        with self._decision_lock:
            request = self._answerable(tool_call_id, user)
            self.apply(ev.QuestionAnswered(
                tool_call_id=tool_call_id, cancelled=True, reason=reason, user=user, run_id=request.run_id,
            ))

    def _answerable(self, tool_call_id: str, user: str | None) -> QuestionRequest:
        request = self.questions[tool_call_id]
        if request.status != "pending":
            raise ValueError(f"The questions of {tool_call_id!r} were already {request.status}.")
        if not request.answerable:
            raise ValueError(f"The run does not wait for an answer to {tool_call_id!r}; an answerer of its own answers it.")
        if refusal := self.requester_refusal(request, user):
            raise PermissionError(refusal)
        check = self._answer_check
        if check is not None and (refusal := check(request, user)):
            raise PermissionError(refusal)
        return request

    def publish_artifact(
        self,
        artifact_id: str,
        value: Any,
        *,
        kind: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        applied: bool = False,
        run_id: str | None = None,
        tool_call_id: str | None = None,
        actor: str | None = None,
        user: str | None = None,
    ):
        """
        Publish a version of an artifact from the host app rather than a
        tool, e.g. after the user edited a document directly. With
        ``applied=True`` the version becomes the one the host document holds.

        ``run_id``, ``tool_call_id``, ``actor`` and ``user`` record who
        made the version. Called from code an ``AgentRunner`` runs, such
        as a mutator a tool calls, they default to the current run and
        tool call with the actor ``"agent"``; inside ``user_run`` to that
        run and its user; anywhere else to the actor ``"user"`` and
        ``pn.state.user``.
        """
        scope = _current_scope()
        if scope is not None:
            run_id = run_id or scope.run_id
            # A different actor named explicitly is not the one the scope's tool call or user describe.
            if actor is None or actor == scope.actor:
                tool_call_id = tool_call_id or scope.tool_call_id
                actor = scope.actor
                user = user or scope.user
        actor = actor or "user"
        if actor == "user" and user is None:
            user = _session_user()
        self.apply(ev.ArtifactPublished(
            artifact_id=artifact_id, value=value, kind=kind, title=title, metadata=metadata or {}, applied=applied,
            run_id=run_id, tool_call_id=tool_call_id, actor=actor, user=user,
        ))
        return self.artifacts[artifact_id]

    @contextmanager
    def user_run(self, input: Any = None, *, user: str | None = None, run_id: str | None = None) -> Iterator[str]:
        """
        Group a person's edits into a run of their own, yielding its id.

        Emits ``RunStarted`` with the user as ``agent_name`` and ``input``
        (e.g. a description of the edit) on entry and ``RunFinished`` on
        exit, also when the block raises, and makes ``publish_artifact``
        inside the block default to this run, the actor ``"user"`` and
        ``user``, which defaults to ``pn.state.user``. A user run has no
        model calls.

        Meant for a synchronous batch of edits: a top-level user run
        makes the state count as ``running`` while the block is open, so
        do not await inside it. Called from code a run executes, such as
        a tool, it starts a child run of that run instead
        (``parent_run_id``), and versions published in it keep the
        enclosing run's attribution, e.g. the agent and its tool call;
        ``user`` is ignored inside an agent's run. Raises ``ValueError``
        if ``run_id`` is already a run of this state.
        """
        scope = _current_scope()
        if run_id is not None and run_id in self.runs:
            raise ValueError(f"The run {run_id!r} already exists; a user run needs a new id.")
        run_id = run_id or _new_id("run-")
        if scope is not None and scope.run_id is not None:
            parent = self.runs.get(scope.run_id)
            if scope.actor == "user":
                user = user if user is not None else scope.user
                agent_name = user or "user"
            else:
                user = scope.user
                agent_name = (parent.agent_name if parent is not None else None) or scope.actor
            self.apply(ev.RunStarted(run_id=run_id, parent_run_id=scope.run_id, agent_name=agent_name, input=input))
            fields = {"tool_call_id": scope.tool_call_id, "actor": scope.actor, "user": user}
        else:
            user = user if user is not None else _session_user()
            self.apply(ev.RunStarted(run_id=run_id, agent_name=user or "user", input=input))
            fields = {"actor": "user", "user": user}
        try:
            with _scope(run_id=run_id, **fields):
                yield run_id
        finally:
            # The edits that were published before an error happened stand, so the run is recorded as finished.
            self.apply(ev.RunFinished(run_id=run_id))

    def apply_artifact_version(self, artifact_id: str, version: int, user: str | None = None, action: str | None = None):
        """
        Record that a person applied ``version`` (counting from 1) of a
        document artifact to the host document. ``action`` is ``"undo"``
        or ``"redo"`` when applying it undoes or redoes changes, see
        ``Artifact.undo_version``.
        """
        artifact = self.artifacts[artifact_id]
        if not 1 <= version <= len(artifact.versions):
            raise ValueError(f"{artifact_id!r} has no version {version}.")
        if artifact.versions[version - 1].dropped:
            raise ValueError(f"Version {version} of {artifact_id!r} was dropped and cannot be applied.")
        if action not in (None, "undo", "redo"):
            raise ValueError(f"action must be 'undo', 'redo' or None, not {action!r}.")
        self.apply(ev.ArtifactApplied(artifact_id=artifact_id, version=version, user=user, action=action))

    def drop_artifact_versions(self, artifact_id: str, before: int) -> list[int]:
        """
        Drop the values of the versions of a document artifact numbered
        below ``before``, except the applied one, and return the numbers
        dropped. The artifact lets go of the values, so they are freed once
        nothing else holds them: ``state.events`` keeps the events that
        published them unless ``max_events`` trims them, so a long editing
        session bounds its memory with both.

        A dropped version keeps its number, run, actor, user, tool call,
        metadata and time, so version numbers never shift, but its
        ``value`` becomes None and ``dropped`` True. It leaves the undo and
        redo history: undo stops at the oldest version kept, an
        ``undo_run`` or ``redo_run`` whose target was dropped has nothing
        to do, and applying it raises ``ValueError``. Recorded as an
        ``ArtifactVersionsDropped`` event, so a replay drops the same
        versions. Raises ``ValueError`` if ``before`` is below 1 or the
        artifact is not a document.
        """
        if before < 1:
            raise ValueError(f"before must be at least 1, not {before}.")
        artifact = self.artifacts[artifact_id]
        if artifact.applied is None:
            raise ValueError(f"{artifact_id!r} is not a document, so it has no versions to drop.")
        numbers = [
            v.version for v in artifact.versions[: before - 1]
            if not v.dropped and v.version != artifact.applied
        ]
        if not numbers:
            return []
        self.apply(ev.ArtifactVersionsDropped(artifact_id=artifact_id, before=before))
        return numbers

    def undo(
        self, artifact_id: str, *, user: str | None = None, on_apply: _OnApply | None = None,
    ) -> ArtifactVersion | None:
        """
        Undo the last change to the applied version of a document artifact:
        apply the version that was applied before it, recorded as an
        ``ArtifactApplied`` event with ``action="undo"``. Undoing a revert
        returns to the version applied before the revert.

        ``on_apply(artifact, version)`` makes the host document match the
        version first; raising or returning False refuses the step, and
        nothing is recorded. It must be synchronous; ``ArtifactView`` awaits
        an async one. ``user`` defaults to ``pn.state.user``. Returns the
        applied version, or None if there was nothing to undo or the step
        was refused.
        """
        return self._step(artifact_id, self.artifacts[artifact_id].undo_version, "undo", user, on_apply)

    def redo(
        self, artifact_id: str, *, user: str | None = None, on_apply: _OnApply | None = None,
    ) -> ArtifactVersion | None:
        """
        Apply again the version the last undo moved away from, recorded with
        ``action="redo"``. Redo lasts until the applied version changes
        other than by undo or redo, i.e. a version is published as applied
        or applied by hand; a proposal, published without ``applied``,
        keeps it. Arguments and result as for ``undo``.
        """
        return self._step(artifact_id, self.artifacts[artifact_id].redo_version, "redo", user, on_apply)

    def undo_run(
        self, artifact_id: str, run_id: str | None = None, *, user: str | None = None,
        on_apply: _OnApply | None = None,
    ) -> ArtifactVersion | None:
        """
        Undo a whole run in one step: apply the version the host held
        before the run first changed the applied version, recorded as one
        ``ArtifactApplied`` event with ``action="undo"``. ``run_id``
        defaults to the run of the applied version, and a child run counts
        as part of its top-level run. ``redo`` steps forward through the
        run's versions again and ``redo_run`` redoes them all. Returns None
        without calling ``on_apply`` if the run is undone already, or if a
        version made outside the run came after the run's first change
        (``Artifact.undo_run_blocked``), since undoing the run would take
        that version back too; ``undo`` still steps back one version
        at a time. Raises ``ValueError`` if the run never changed the
        applied version. Other arguments and result as for ``undo``.
        """
        artifact = self.artifacts[artifact_id]
        return self._step(artifact_id, artifact.undo_run_target(run_id, self.runs), "undo", user, on_apply)

    def redo_run(
        self, artifact_id: str, run_id: str | None = None, *, user: str | None = None,
        on_apply: _OnApply | None = None,
    ) -> ArtifactVersion | None:
        """
        Redo a whole undo in one step, e.g. an ``undo_run``: apply again the
        version the host held before it, recorded as one ``ArtifactApplied``
        event with ``action="redo"``. Without ``run_id`` this redoes the
        last undo; with it, the latest undo still redoable that undid a
        version of that run, and any undos after it, or None if those
        would also redo a version made outside the run. Redo ends
        as for ``redo``. Other arguments and result as for ``undo``.
        """
        artifact = self.artifacts[artifact_id]
        return self._step(artifact_id, artifact.redo_run_target(run_id, self.runs), "redo", user, on_apply)

    def _step(
        self, artifact_id: str, number: int | None, action: str, user: str | None, on_apply: _OnApply | None,
    ) -> ArtifactVersion | None:
        artifact = self.artifacts[artifact_id]
        if number is None or number == artifact.applied:
            return None
        version = artifact.versions[number - 1]
        if on_apply is not None:
            result = on_apply(artifact, version)
            if inspect.isawaitable(result):
                if hasattr(result, "close"):
                    result.close()
                raise TypeError(f"RunState.{action} needs a synchronous on_apply; ArtifactView awaits async ones.")
            if result is False:
                return None
        self.apply_artifact_version(
            artifact_id, number, user=user if user is not None else _session_user(), action=action,
        )
        return version

    def _run_tree(self, run_id: str) -> list[str]:
        """``run_id`` followed by the ids of its child runs, their children and so on, in the order they started."""
        children: dict[str, list[str]] = {}
        for rid, run in self.runs.items():
            if run.parent_run_id is not None:
                children.setdefault(run.parent_run_id, []).append(rid)
        tree, queue = [], [run_id]
        while queue:
            rid = queue.pop(0)
            if rid in tree:
                continue
            tree.append(rid)
            queue += children.get(rid, [])
        return tree

    def _published_in(self, run_ids: Iterable[str]) -> list[tuple[Artifact, ArtifactVersion]]:
        """The artifact versions published in any of ``run_ids``, as (artifact, version) pairs in time order."""
        runs = set(run_ids)
        published = [(a, v) for a in self.artifacts for v in a.versions if v.run_id in runs]
        published.sort(key=lambda p: p[1].created_at if p[1].created_at is not None else 0)
        return published

    def span(self, run_id: str) -> RunSpan:
        """
        Everything the run ``run_id`` and its child runs did, as a
        ``RunSpan``: the question, each model request with the tool calls
        it issued, the agent's messages, the artifact versions published
        and the errors. Raises ``KeyError`` if the state has no such run,
        e.g. because the events of an older session were not loaded.

        Reads the items and artifact versions once, so it costs time in
        proportion to the session, and is meant to be called when a person
        asks for the span rather than on every event.
        """
        run = self.runs[run_id]
        ids = self._run_tree(run_id)
        tree = set(ids)
        items = [i for i in self.items if i.run_id in tree]
        question = run.input if isinstance(run.input, str) and run.input.strip() else None
        if question is None:
            question = next((
                i.content for i in items if isinstance(i, MessageState) and i.role == "user" and i.content
            ), None)
        published = self._published_in(ids)
        runs = tuple(self.runs[r] for r in ids)
        model_calls = tuple(i for i in items if isinstance(i, ModelCallState))
        tool_calls = tuple(i for i in items if isinstance(i, ToolCallState))
        errors = _span_errors(runs, model_calls, tool_calls)
        return RunSpan(
            run=run, runs=runs, question=question, steps=tuple(_nest_steps(items)),
            messages=tuple(i for i in items if isinstance(i, MessageState) and i.role == "assistant" and i.kind == "text"),
            model_calls=model_calls, tool_calls=tool_calls, published=tuple(published), errors=errors,
            questions=tuple(c.question for c in tool_calls if c.question is not None),
            notes=tuple(_notes(runs)),
        )

    # Event handlers

    def _add_item(self, item):
        self.items = [*self.items, item]

    def _update_running(self):
        self.running = any(r.status == "running" and r.parent_run_id is None for r in self.runs.values())

    def _on_run_started(self, event: ev.RunStarted):
        run = RunInfo(
            run_id=event.run_id, parent_run_id=event.parent_run_id, thread_id=event.thread_id,
            agent_name=event.agent_name, input=event.input, user=event.user, session_id=event.session_id,
            started_at=event.timestamp,
        )
        self.runs = {**self.runs, event.run_id: run}
        if event.conversation_id is not None and event.conversation_id != self.conversation_id:
            prefix = f"{event.conversation_id}\x1f"
            self.param.update(
                conversation_id=event.conversation_id,
                chat_grants=[g for g in self.chat_grants if g.startswith(prefix)],
            )
        self._response_marks[event.run_id] = self.items[-1] if self.items else None
        self._update_running()

    def _on_run_finished(self, event: ev.RunFinished):
        if run := self.runs.get(event.run_id):
            run.param.update(status="finished", result=event.result, ended_at=event.timestamp)
        self._update_running()

    def _on_run_error(self, event: ev.RunError):
        run = self.runs.get(event.run_id)
        if run is not None:
            status = "cancelled" if event.code == "cancelled" else "error"
            run.param.update(status=status, error=event.message, ended_at=event.timestamp)
        # A sub-run's error reaches its parent, which may recover; a cancellation is the user's own doing.
        if event.code != "cancelled" and (run is None or run.parent_run_id is None):
            message = MessageState(
                message_id=_new_id("msg-"), kind="error", content=event.message, finished=True,
                run_id=event.run_id, created_at=event.timestamp,
            )
            self.messages = {**self.messages, message.message_id: message}
            self._add_item(message)
        for call in self.tool_calls.values():
            if call.run_id != event.run_id:
                continue
            if call.status == "pending":
                call.param.update(status="not_run", ended_at=event.timestamp)
            elif call.status == "running":
                call.param.update(status="failed", error=call.error or event.message, ended_at=event.timestamp)
        for request in self.model_calls.values():
            if request.run_id == event.run_id and request.status == "running":
                request.param.update(status="failed", error=event.message, ended_at=event.timestamp)
        self._update_running()

    def _on_step_started(self, event: ev.StepStarted):
        if run := self.runs.get(event.run_id):
            run.steps = [*run.steps, event.step_name]

    def _start_message(self, event, kind: str, role: str = "assistant"):
        if event.message_id in self.messages:
            return
        message = MessageState(
            message_id=event.message_id, role=role, kind=kind,
            run_id=event.run_id, created_at=event.timestamp,
        )
        self.messages = {**self.messages, event.message_id: message}
        self._add_item(message)

    def _end_message(self, event):
        if message := self.messages.get(event.message_id):
            message.finished = True

    def _on_text_message_start(self, event: ev.TextMessageStart):
        self._start_message(event, "text", event.role)

    def _on_text_message_end(self, event: ev.TextMessageEnd):
        self._end_message(event)

    def _on_thinking_start(self, event: ev.ThinkingStart):
        self._start_message(event, "thinking")

    def _on_thinking_end(self, event: ev.ThinkingEnd):
        self._end_message(event)

    def _on_tool_call_start(self, event: ev.ToolCallStart):
        if event.tool_call_id in self.tool_calls:
            return
        call = ToolCallState(
            tool_call_id=event.tool_call_id, tool_name=event.tool_name, run_id=event.run_id,
            parent_message_id=event.parent_message_id, started_at=event.timestamp,
        )
        self.tool_calls = {**self.tool_calls, event.tool_call_id: call}
        self._add_item(call)

    def _on_tool_call_end(self, event: ev.ToolCallEnd):
        call = self.tool_calls.get(event.tool_call_id)
        if call is not None and call.status == "pending":
            call.param.update(status="running", args=_parse_partial_json(call.args_text))

    def _on_tool_call_result(self, event: ev.ToolCallResult):
        call = self.tool_calls.get(event.tool_call_id)
        if call is None:
            return
        if call.question is not None and call.question.status == "pending":
            # Something other than this state answered, e.g. an AskUser answerer of the run's own, or the call failed.
            self._close_question(call.question, event)
        if event.is_error:
            call.param.update(status="failed", error=str(event.content), result=event.content, ended_at=event.timestamp)
        else:
            call.param.update(status="success", result=event.content, ended_at=event.timestamp)

    def _on_state_snapshot(self, event: ev.StateSnapshot):
        self.agent_state = copy.deepcopy(event.snapshot)

    def _on_state_delta(self, event: ev.StateDelta):
        self.agent_state = _apply_json_patch(self.agent_state, event.delta)

    def _on_artifact_published(self, event: ev.ArtifactPublished):
        self.artifacts.publish(
            event.artifact_id, event.value, kind=event.kind, title=event.title,
            tool_call_id=event.tool_call_id, metadata=event.metadata, created_at=event.timestamp,
            applied=event.applied, run_id=event.run_id, user=event.user,
            # Recordings made before versions recorded their actor only have the tool call that published them.
            actor=event.actor or ("agent" if event.tool_call_id else None),
        )

    def _on_artifact_applied(self, event: ev.ArtifactApplied):
        if event.artifact_id in self.artifacts:
            self.artifacts.mark_applied(event.artifact_id, event.version, action=event.action)

    def _on_artifact_versions_dropped(self, event: ev.ArtifactVersionsDropped):
        if event.artifact_id in self.artifacts:
            self.artifacts.drop_versions(event.artifact_id, event.before)

    def _on_approval_requested(self, event: ev.ApprovalRequested):
        request = ApprovalRequest(
            tool_call_id=event.tool_call_id, tool_name=event.tool_name, args=dict(event.args),
            schema=event.schema, description=event.description,
            requested_at=event.timestamp, run_id=event.run_id,
            labels=dict(event.labels) if event.labels else None, flagged=event.reason, timeout=event.timeout,
            grant=event.grant,
        )
        self.approvals = {**self.approvals, event.tool_call_id: request}
        self.pending_approvals = [*self.pending_approvals, request]
        call = self.tool_calls.get(event.tool_call_id)
        if call is None:
            call = ToolCallState(
                tool_call_id=event.tool_call_id, tool_name=event.tool_name,
                run_id=event.run_id, started_at=event.timestamp,
            )
            self.tool_calls = {**self.tool_calls, event.tool_call_id: call}
            self._add_item(call)
        call.param.update(status="awaiting_approval", approval=request, args=dict(event.args))

    def _on_approval_resolved(self, event: ev.ApprovalResolved):
        request = self.approvals[event.tool_call_id]
        request._decision = event
        request.param.update(
            status="approved" if event.approved else "denied",
            final_args=event.args if event.approved else None,
            reason=event.reason, user=event.user, actor=event.actor, resolved_at=event.timestamp,
            for_chat=bool(event.for_chat),
        )
        if request.for_chat and request.grant not in self.chat_grants:
            self.chat_grants = [*self.chat_grants, request.grant]
        self.pending_approvals = [r for r in self.pending_approvals if r is not request]
        if call := self.tool_calls.get(event.tool_call_id):
            if event.approved:
                call.param.update(status="running", args=event.args if event.args is not None else call.args)
            else:
                call.param.update(status="denied", error=event.reason, ended_at=event.timestamp)

    def _on_question_asked(self, event: ev.QuestionAsked):
        if (request := self.questions.get(event.tool_call_id)) is not None:
            # The adapter asks again once the call reaches the person rather than an answerer of the run's own.
            if event.answerable and not request.answerable and request.status == "pending" and request.run_id == event.run_id:
                request.answerable = True
                self.pending_questions = [*self.pending_questions, request]
            return
        request = QuestionRequest(
            tool_call_id=event.tool_call_id, tool_name=event.tool_name, request_id=event.request_id,
            questions=[dict(q) for q in event.questions], requested_at=event.timestamp, run_id=event.run_id,
            answerable=event.answerable,
        )
        self.questions = {**self.questions, event.tool_call_id: request}
        if request.answerable:
            self.pending_questions = [*self.pending_questions, request]
        call = self.tool_calls.get(event.tool_call_id)
        if call is None:
            call = ToolCallState(
                tool_call_id=event.tool_call_id, tool_name=event.tool_name or "", run_id=event.run_id,
                started_at=event.timestamp,
            )
            self.tool_calls = {**self.tool_calls, event.tool_call_id: call}
            self._add_item(call)
        call.param.update(status="awaiting_answer", question=request)

    def _on_question_answered(self, event: ev.QuestionAnswered):
        request = self.questions[event.tool_call_id]
        answers = [] if event.cancelled else request.check(event.answers)
        request._answer = event
        request.param.update(
            status="cancelled" if event.cancelled else "answered", answers=answers, reason=event.reason,
            user=event.user, actor=event.actor, resolved_at=event.timestamp,
        )
        self.pending_questions = [r for r in self.pending_questions if r is not request]
        call = self.tool_calls.get(event.tool_call_id)
        if call is not None and call.status == "awaiting_answer":
            call.status = "running"

    def _close_question(self, request: QuestionRequest, result: ev.ToolCallResult):
        content = result.content
        answers = []
        actor = "run" if request.answerable else "answerer"
        if result.is_error:
            request.param.update(status="cancelled", actor=actor, reason=str(content), resolved_at=result.timestamp)
            self.pending_questions = [r for r in self.pending_questions if r is not request]
            return
        # Best effort from the tool's result, for display: a typed answer equal to an option label reads as picked,
        # and a several-item answer that is not all labels reads as one typed answer.
        if isinstance(content, dict):
            options = {q.get("header"): {o.get("label") for o in q.get("options") or []} for q in request.questions}
            for header, values in content.items():
                values = list(values) if isinstance(values, (list, tuple)) else [values]
                if all(v in options.get(header, ()) for v in values):
                    answers.append({"header": header, "selected": values, "custom_answer": None})
                else:
                    answers.append({"header": header, "selected": [], "custom_answer": " ".join(map(str, values))})
        request.param.update(
            status="answered" if answers else "cancelled", answers=answers, actor=actor,
            reason=None if answers else (content if isinstance(content, str) else None), resolved_at=result.timestamp,
        )
        self.pending_questions = [r for r in self.pending_questions if r is not request]

    def _on_model_request_started(self, event: ev.ModelRequestStarted):
        if event.request_id in self.model_calls:
            return
        request = ModelCallState(
            request_id=event.request_id, model=event.model, run_id=event.run_id, started_at=event.timestamp,
        )
        self.model_calls = {**self.model_calls, event.request_id: request}
        self._add_item(request)

    def _on_usage(self, event: ev.Usage):
        request = self.model_calls.get(event.request_id) if event.request_id else None
        parent = self.model_calls.get(event.attempt_of) if event.attempt_of else None
        if (request is not None and request.status != "running") or (
            parent is not None and event.request_id and any(a.request_id == event.request_id for a in parent.attempts)
        ):
            # A request is reported once; a repeated Usage would count its tokens twice.
            return
        if run := self.runs.get(event.run_id):
            run.usage = [*run.usage, event]
        if parent is not None and request is None:
            # Attempts belong to their request rather than the timeline, which stays append-only.
            parent.attempts = [*parent.attempts, event]
            return
        if request is None:
            request = self._insert_model_call(event)
        request.param.update(
            model=event.model or request.model, status="failed" if event.error else "success",
            input_tokens=event.input_tokens, output_tokens=event.output_tokens, cached_tokens=event.cached_tokens,
            cost_usd=event.cost_usd, tool_call_ids=list(event.tool_call_ids), error=event.error,
            finish_reason=event.finish_reason, provider_response_id=event.provider_response_id,
            ended_at=event.timestamp, elapsed=event.duration,
        )
        if event.run_id in self._response_marks:
            self._response_marks[event.run_id] = self.items[-1] if self.items else None

    def _insert_model_call(self, event: ev.Usage) -> ModelCallState:
        # The response's text and tool calls are in the timeline already, so the call goes before them.
        started = event.timestamp - event.duration if event.duration is not None else event.timestamp
        request = ModelCallState(
            request_id=event.request_id or _new_id("req-"), model=event.model, run_id=event.run_id, started_at=started,
        )
        self.model_calls = {**self.model_calls, request.request_id: request}
        items = list(self.items)
        index = len(items)
        if event.run_id in self._response_marks:
            mark = self._response_marks[event.run_id]
            index = 0 if mark is None else next((i + 1 for i in range(len(items) - 1, -1, -1) if items[i] is mark), index)
        items.insert(index, request)
        self.items = items
        return request

    def _on_guardrail_fired(self, event: ev.GuardrailFired):
        if run := self.runs.get(event.run_id):
            run.guardrails = [*run.guardrails, event]

    def _on_capability_reported(self, event: ev.CapabilityReported):
        if run := self.runs.get(event.run_id):
            run.capabilities = [*run.capabilities, event]

    def _on_notice_injected(self, event: ev.NoticeInjected):
        if run := self.runs.get(event.run_id):
            run.notices = [*run.notices, event]


def _split_pointer(path: str) -> list[str]:
    if not path:
        return []
    return [p.replace("~1", "/").replace("~0", "~") for p in path.lstrip("/").split("/")]


def _resolve(doc, parts):
    for part in parts:
        doc = doc[int(part)] if isinstance(doc, list) else doc[part]
    return doc


def _apply_json_patch(document: dict[str, Any], patch: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply an RFC 6902 patch, returning a new document."""
    doc = copy.deepcopy(document)
    for op in patch:
        parts = _split_pointer(op["path"])
        kind = op["op"]
        if kind in ("move", "copy"):
            src = _split_pointer(op["from"])
            value = copy.deepcopy(_resolve(doc, src))
            if kind == "move":
                parent = _resolve(doc, src[:-1])
                del parent[int(src[-1]) if isinstance(parent, list) else src[-1]]
            kind, op = "add", {"value": value}
        if kind == "test":
            if _resolve(doc, parts) != op["value"]:
                raise ValueError(f"JSON patch test failed at {op['path']!r}")
            continue
        if not parts:
            if kind in ("add", "replace"):
                doc = copy.deepcopy(op["value"])
            continue
        parent, key = _resolve(doc, parts[:-1]), parts[-1]
        if isinstance(parent, list):
            index = len(parent) if key == "-" else int(key)
            if kind == "add":
                parent.insert(index, op["value"])
            elif kind == "replace":
                parent[index] = op["value"]
            elif kind == "remove":
                del parent[index]
        elif kind in ("add", "replace"):
            parent[key] = op["value"]
        elif kind == "remove":
            del parent[key]
    return doc


__all__ = [
    "ApprovalRequest",
    "MessageState",
    "ModelCallState",
    "QuestionRequest",
    "RunInfo",
    "RunSpan",
    "RunState",
    "SpanError",
    "ToolCallState",
]
