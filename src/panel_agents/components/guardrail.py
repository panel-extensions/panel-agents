"""
Show what guardrails did during a session's runs.

``GuardrailLog`` lists every ``GuardrailFired`` event in a ``RunState``,
newest first, so a person can see which checks fired, at which stage and
why, alongside the chat.
"""

from __future__ import annotations

from typing import Any

import panel_material_ui as pmui
import param
from panel.viewable import Viewer

from .. import events as ev
from ..security import _escape_markdown
from ..state import RunState

STAGE_LABELS = {"input": "Prompt", "output": "Answer", "tool_args": "Tool call", "tool_result": "Tool result"}

ACTION_LABELS = {
    "block": "Blocked", "raise": "Stopped", "retry": "Retried", "replace": "Redacted", "approve": "Escalated",
}

_SEVERITY_COLORS = {"block": "error", "warning": "warning", "info": "info"}


def guardrail_label(event: ev.GuardrailFired) -> str:
    """'Redacted · Tool result (lookup_customer)': what the guardrail did, and to what."""
    action = ACTION_LABELS.get(event.action or "", "Flagged")
    stage = STAGE_LABELS.get(event.stage or "", "")
    if event.tool_name and event.stage in ("tool_args", "tool_result"):
        stage = f"{stage} ({event.tool_name})"
    return f"{action} · {stage}" if stage else action


class GuardrailLog(Viewer):
    """
    The guardrail events of a session, newest first.

    Each entry names the guardrail, what it did and to which stage, and its
    message, rendered as plain text since it can quote flagged content.
    """

    state = param.ClassSelector(class_=RunState, doc="The session's runs.")

    empty_message = param.String(default="No guardrail has fired yet.")

    limit = param.Integer(default=None, allow_None=True, bounds=(1, None), doc="""
        How many of the latest events are shown, or None for all.""")

    def __init__(self, state: RunState | None = None, **params):
        if state is not None:
            params["state"] = state
        super().__init__(**params)
        self._entries = pmui.Column(sizing_mode="stretch_width", margin=0)
        self._watchers: dict[str, Any] = {}
        self._state_watcher: tuple[RunState, Any] | None = None
        self._watch_state()

    @param.depends("state", watch=True)
    def _watch_state(self):
        for run, watcher in self._watchers.values():
            run.param.unwatch(watcher)
        self._watchers = {}
        if self._state_watcher is not None:
            state, watcher = self._state_watcher
            state.param.unwatch(watcher)
            self._state_watcher = None
        if self.state is not None:
            self._state_watcher = (self.state, self.state.param.watch(self._watch_runs, "runs"))
        self._watch_runs()

    def _watch_runs(self, *_):
        runs = self.state.runs if self.state is not None else {}
        for run_id, run in runs.items():
            if run_id not in self._watchers:
                self._watchers[run_id] = (run, run.param.watch(self._update, "guardrails"))
        for run_id in [r for r in self._watchers if r not in runs]:
            run, watcher = self._watchers.pop(run_id)
            run.param.unwatch(watcher)
        self._update()

    @property
    def events(self) -> list[ev.GuardrailFired]:
        """Every guardrail event in the state, oldest first."""
        if self.state is None:
            return []
        fired = [g for run in self.state.runs.values() for g in run.guardrails]
        return sorted(fired, key=lambda g: g.timestamp)

    @param.depends("limit", "empty_message", watch=True)
    def _update(self, *_):
        fired = self.events[::-1]
        if self.limit is not None:
            fired = fired[: self.limit]
        if not fired:
            self._entries.objects = [
                pmui.Typography(self.empty_message, variant="body2", color="text.secondary", margin=(4, 2))
            ]
            return
        self._entries.objects = [self._entry(g) for g in fired]

    def _entry(self, event: ev.GuardrailFired) -> pmui.Alert:
        return pmui.Alert(
            object=_escape_markdown(event.message or "No reason given."),
            title=f"{guardrail_label(event)}: {event.name}",
            severity=_SEVERITY_COLORS.get(event.severity, "warning"),
            variant="outlined", sizing_mode="stretch_width", margin=(0, 0, 8, 0),
            css_classes=["guardrail-entry"],
        )

    def __panel__(self):
        return self._entries


def guardrail_summary(run_guardrails: list[ev.GuardrailFired]) -> str:
    """'2 guardrails fired: Redacted · Tool result, Blocked · Answer' for a run's usage line."""
    if not run_guardrails:
        return ""
    labels = list(dict.fromkeys(guardrail_label(g) for g in run_guardrails))
    noun = "guardrail" if len(run_guardrails) == 1 else "guardrails"
    return f"{len(run_guardrails)} {noun} fired: {', '.join(labels)}"


def guardrail_severity(run_guardrails: list[ev.GuardrailFired]) -> str:
    """The worst severity among a run's guardrail events: 'block', 'warning' or 'info'."""
    severities = {g.severity for g in run_guardrails}
    return next((s for s in ("block", "warning") if s in severities), "info")


__all__ = ["GuardrailLog", "guardrail_label", "guardrail_severity", "guardrail_summary"]
