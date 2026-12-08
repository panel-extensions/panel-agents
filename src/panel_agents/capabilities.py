"""
What the capabilities of an agent report, in words a person can read.

Adapters turn the events and notices of an agent framework's capabilities,
such as those of pydantic-ai-harness, into ``CapabilityReported`` and
``NoticeInjected`` events. They are matched by their namespaced kind, e.g.
``"detect_loops.nudge"``, so nothing here imports the framework. Each
known kind has a severity and a one-line summary; a kind nobody registered
is still recorded, with a summary made from its name.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

Severity = Literal["debug", "info", "warning", "block"]

_SEVERITIES = ("debug", "info", "warning", "block")


@dataclass(frozen=True)
class CapabilityKind:
    """
    How events or notices of one kind are shown.

    Parameters
    ----------
    severity
        ``debug`` records the event without listing it as a note, for
        frequent measurements; ``info``, ``warning`` and ``block`` are
        listed, the last two highlighted. A callable takes the event's
        data and returns one of these.
    summary
        One line for a person: a string, formatted with the event's data,
        or a callable taking the data.
    """

    severity: Severity | Callable[[Mapping[str, Any]], Severity] = "info"

    summary: str | Callable[[Mapping[str, Any]], str] | None = None


CAPABILITY_KINDS: dict[str, CapabilityKind] = {}


def register_capability_kind(
    kind: str,
    *,
    severity: Severity | Callable[[Mapping[str, Any]], Severity] = "info",
    summary: str | Callable[[Mapping[str, Any]], str] | None = None,
):
    """
    Register how events or notices of ``kind`` are shown, replacing any
    earlier registration, e.g. to quiet a frequent event with
    ``severity="debug"``.
    """
    if isinstance(severity, str) and severity not in _SEVERITIES:
        raise ValueError(f"severity must be one of {_SEVERITIES}, not {severity!r}.")
    CAPABILITY_KINDS[kind] = CapabilityKind(severity=severity, summary=summary)


def _humanize(kind: str) -> str:
    namespace, _, name = kind.rpartition(".")
    words = (namespace or name).replace("_", " ").replace(".", " ").strip()
    text = f"{words}: {name.replace('_', ' ')}" if namespace else words
    return text[:1].upper() + text[1:]


def describe(kind: str, data: Mapping[str, Any] | None = None) -> tuple[Severity, str]:
    """The severity and one-line summary of an event or notice of ``kind`` with ``data``."""
    data = data or {}
    spec = CAPABILITY_KINDS.get(kind)
    if spec is None:
        return "info", _humanize(kind)
    try:
        severity = spec.severity(data) if callable(spec.severity) else spec.severity
        if callable(spec.summary):
            summary = spec.summary(data)
        elif spec.summary:
            summary = spec.summary.format_map(_Defaulting(data))
        else:
            summary = _humanize(kind)
    except Exception:
        # A summary is a convenience; an event with unexpected fields must still be recorded.
        return "info", _humanize(kind)
    return (severity if severity in _SEVERITIES else "info"), summary


class _Defaulting(dict):
    def __missing__(self, key):
        return "?"


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _tokens(value: Any) -> str:
    n = _number(value)
    if n is None:
        return "?"
    if n >= 10_000:
        return f"{n / 1000:,.0f}k"
    return f"{n:,.0f}"


def _usd(value: Any) -> str:
    n = _number(value)
    return "?" if n is None else (f"${n:,.4f}" if 0 < abs(n) < 0.01 else f"${n:,.2f}")


def context_fraction(data: Mapping[str, Any]) -> float | None:
    """The share of the context window used, from a context usage measurement."""
    fraction = _number(data.get("fraction"))
    if fraction is not None:
        return fraction
    used, window = _number(data.get("used_tokens")), _number(data.get("window_tokens"))
    return used / window if used is not None and window else None


def _context_summary(data: Mapping[str, Any]) -> str:
    fraction = context_fraction(data)
    share = f" ({fraction:.0%})" if fraction is not None else ""
    return f"Context: {_tokens(data.get('used_tokens'))} of {_tokens(data.get('window_tokens'))} tokens{share}"


def _budgets(data: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [b for b in data.get("budgets") or () if isinstance(b, Mapping)]


def _spend_severity(data: Mapping[str, Any]) -> Severity:
    budgets = _budgets(data)
    if any(b.get("exhausted") for b in budgets):
        return "block"
    return "warning" if any(b.get("warning") for b in budgets) else "debug"


def _spend_summary(data: Mapping[str, Any]) -> str:
    text = f"Spent {_usd(data.get('usd'))}" + (f" on {data['model']}" if data.get("model") else "")
    for budget in _budgets(data):
        name = budget.get("name") or budget.get("window") or "budget"
        if budget.get("exhausted"):
            return f"{text}; the {name} budget is spent"
        if budget.get("warning"):
            left = budget.get("remaining_usd")
            return f"{text}; the {name} budget is nearly spent" + (f" ({_usd(left)} left)" if left is not None else "")
    return text


def _cache_bust_summary(data: Mapping[str, Any]) -> str:
    missed = data.get("missed_tokens")
    return "The prompt cache was not used" + (f": {_tokens(missed)} tokens missed it" if missed is not None else "")


def _tool_budget_summary(data: Mapping[str, Any]) -> str:
    tool = data.get("tool_name")
    return f"The tool budget refused a call to {tool}" if tool else "The tool budget refused a call"


def _compaction_summary(data: Mapping[str, Any]) -> str:
    before, after, changed = data.get("messages_before"), data.get("messages_after"), data.get("messages_changed")
    if before is not None and after is not None and before != after:
        return f"The history sent to the model was compacted from {before} to {after} messages"
    if changed:
        return f"The history sent to the model was compacted: {changed} {'message' if changed == 1 else 'messages'} shortened"
    return "The history sent to the model was compacted"


_DEFAULT_KINDS: dict[str, CapabilityKind] = {
    # Events
    "report_context_usage.measured": CapabilityKind("debug", _context_summary),
    "spend_limits.recorded": CapabilityKind(_spend_severity, _spend_summary),
    "warn_on_cache_busts.cache_bust_detected": CapabilityKind("warning", _cache_bust_summary),
    "warn_on_cache_busts.cache_not_enabled": CapabilityKind("debug", "Prompt caching is not enabled for this model"),
    "system_reminders.fired": CapabilityKind("debug", "A system reminder fired"),
    "require_verification.completion_unverified": CapabilityKind("warning", "The agent finished without verifying its work"),
    "tool_budgets.refused": CapabilityKind("warning", _tool_budget_summary),
    "compaction.applied": CapabilityKind("info", _compaction_summary),
    "ask_user.requested": CapabilityKind("info", "The agent asked a question"),
    "ask_user.answered": CapabilityKind("info", "The question was answered"),
    "planning.created": CapabilityKind("info", "The agent made a plan"),
    "planning.updated": CapabilityKind("debug", "The agent updated its plan"),
    "planning.status_changed": CapabilityKind("debug", "A step of the plan changed status"),
    "planning.completed": CapabilityKind("info", "The agent completed its plan"),
    # Notices
    "detect_loops.nudge": CapabilityKind("warning", "The agent was nudged out of a loop"),
    "warn_near_limits.limit_warning": CapabilityKind("warning", "The agent was warned it is near its limits"),
    "wrap_up_at_limits.wrap_up": CapabilityKind("warning", "The agent was told to wrap up at its limits"),
    "report_remaining_budget.remaining_budget": CapabilityKind("debug", "The agent was told its remaining budget"),
    "system_reminders.reminder": CapabilityKind("info", "The agent was given a system reminder"),
    "system_reminders.generated_reminder": CapabilityKind("info", "The agent was given a system reminder"),
    "compaction.receipt": CapabilityKind("info", "The agent was told part of its history was compacted"),
    "reset_compaction.notice": CapabilityKind("info", "The agent was told its history was reset"),
    "label_cross_model_history.notice": CapabilityKind("info", "The agent was told earlier turns came from another model"),
    "trajectory_judge.steering": CapabilityKind("warning", "A judge steered the agent"),
    "require_verification.verification_required": CapabilityKind("warning", "The agent was asked to verify its work"),
    "planning.plan_reminder": CapabilityKind("debug", "The agent was reminded of its plan"),
}

CAPABILITY_KINDS.update(_DEFAULT_KINDS)


__all__ = ["CAPABILITY_KINDS", "CapabilityKind", "context_fraction", "describe", "register_capability_kind"]
