"""A run's collapsible step summary and notices as one compiled component.

Steps, model calls and notices travel to the browser as plain dicts (or
:class:`StepItem` / :class:`Notice` dataclasses). Opening and closing the
block, showing model calls or notice details, copying code or details, and
ticking the elapsed time of a running step all happen in the browser. Python
only hears about toggle changes and user actions (step links, trace, and
notice buttons).
"""

from __future__ import annotations

import time
import typing as t
from collections.abc import Callable
from dataclasses import dataclass

import param

from ._compiled import DIST_PATH, CompiledComponent

STEP_STATUSES = frozenset({"running", "pending", "success", "failed", "denied", "stopped"})
NOTICE_SEVERITIES = frozenset({"info", "warning", "error"})
ACTION_VARIANTS = frozenset({"contained", "outlined", "text"})


def _valid_index(value: t.Any, length: int) -> bool:
    return type(value) is int and 0 <= value < length


@dataclass(frozen=True)
class StepItem:
    """One row inside a :class:`StepList`.

    Attributes
    ----------
    id
        Identifier of the step, echoed back when its link action is clicked.
    label
        Primary text of the step, e.g. ``"Ran a query"``.
    status
        One of ``"running"``, ``"pending"``, ``"success"``, ``"failed"``,
        ``"denied"`` or ``"stopped"``.
    detail
        Optional secondary text: trailing the label on the row with
        ``variant="log"``, a line under it with ``variant="summary"``.
    error
        Optional error text shown in the theme's error colour.
    approval
        Optional approval decision line, e.g. ``"Approved by ada"``.
    duration
        How long the step took in seconds once finished.
    started
        Server epoch timestamp (seconds) while the step is running, so the
        browser counts up its elapsed time without server round-trips.
    code
        Optional code or query snippet shown under the step with a copy button.
    code_label
        Accessible label and tooltip for the snippet's copy button.
    action_label
        Optional link button (e.g. ``"View SQL"``) that fires a
        ``"step_action"`` event with this step's ``id``. It shows inside the
        opened row with ``variant="log"`` and below the step list with
        ``variant="summary"``.
    action_icon
        Material icon name for the step's link button.
    details
        Optional preformatted text revealed when the step's row is opened,
        e.g. the tool name and its arguments.
    diff
        Optional change shown when the row is opened, one line per entry;
        lines starting with ``-`` or ``+`` are coloured as removals and additions.
    note
        Optional follow-up line shown under the step's reason, e.g.
        ``"Retried in a later step, which succeeded."``.
    """

    id: str
    label: str
    status: str = "success"
    detail: str = ""
    error: str = ""
    approval: str = ""
    duration: float | None = None
    started: float | None = None
    code: str = ""
    code_label: str = "Copy"
    action_label: str = ""
    action_icon: str = "code"
    details: str = ""
    diff: str = ""
    note: str = ""

    def __post_init__(self):
        if self.status not in STEP_STATUSES:
            raise ValueError(f"StepItem.status must be one of {sorted(STEP_STATUSES)}, not {self.status!r}.")

    @classmethod
    def coerce(cls, spec: StepItem | t.Mapping[str, t.Any]) -> StepItem:
        """Build a :class:`StepItem` from an existing one or a dict."""
        if isinstance(spec, StepItem):
            return spec
        if not isinstance(spec, t.Mapping):
            raise TypeError(f"A step must be a StepItem or dict, not {type(spec).__name__}.")
        duration = spec.get("duration")
        return cls(
            id=str(spec.get("id", "")),
            label=str(spec.get("label") or ""),
            status=str(spec.get("status", "success")),
            detail=str(spec.get("detail") or ""),
            error=str(spec.get("error") or ""),
            approval=str(spec.get("approval") or ""),
            duration=float(duration) if duration is not None else None,
            started=float(spec["started"]) if spec.get("started") is not None else None,
            code=str(spec.get("code") or ""),
            code_label=str(spec.get("code_label") or "Copy"),
            action_label=str(spec.get("action_label") or ""),
            action_icon=str(spec.get("action_icon") or "code"),
            details=str(spec.get("details") or ""),
            diff=str(spec.get("diff") or ""),
            note=str(spec.get("note") or ""),
        )

    def to_dict(self) -> dict[str, t.Any]:
        """Serialize to the dict format consumed by ``step_list.jsx``."""
        data: dict[str, t.Any] = {
            "id": self.id,
            "label": self.label,
            "status": self.status,
        }
        if self.detail:
            data["detail"] = self.detail
        if self.error:
            data["error"] = self.error
        if self.approval:
            data["approval"] = self.approval
        if self.duration is not None:
            data["duration"] = self.duration
        elif self.started is not None:
            data["started"] = self.started
        if self.code:
            data["code"] = self.code
            if self.code_label != "Copy":
                data["code_label"] = self.code_label
        if self.action_label:
            data["action_label"] = self.action_label
            if self.action_icon != "code":
                data["action_icon"] = self.action_icon
        for key in ("details", "diff", "note"):
            if value := getattr(self, key):
                data[key] = value
        return data


@dataclass(frozen=True)
class NoticeAction:
    """A button or dropdown menu on a :class:`Notice`.

    Attributes
    ----------
    label
        Button text.
    icon
        Optional Material icon name.
    variant
        Material button variant: ``"contained"``, ``"outlined"`` or ``"text"``.
    menu
        Optional sequence of menu item labels. Clicking opens a menu and sends
        the picked item's index to Python.
    details
        When True, clicking toggles the notice's ``details`` block in the
        browser without sending an event to Python.
    """

    label: str
    icon: str = ""
    variant: str = "outlined"
    menu: tuple[str, ...] = ()
    details: bool = False

    def __post_init__(self):
        if self.variant not in ACTION_VARIANTS:
            raise ValueError(f"NoticeAction.variant must be one of {sorted(ACTION_VARIANTS)}, not {self.variant!r}.")

    @classmethod
    def coerce(cls, spec: NoticeAction | t.Mapping[str, t.Any]) -> NoticeAction:
        """Build a :class:`NoticeAction` from an existing one or a dict."""
        if isinstance(spec, NoticeAction):
            return spec
        if not isinstance(spec, t.Mapping):
            raise TypeError(f"A notice action must be a NoticeAction or dict, not {type(spec).__name__}.")
        menu = spec.get("menu") or ()
        return cls(
            label=str(spec.get("label") or ""),
            icon=str(spec.get("icon") or ""),
            variant=str(spec.get("variant") or "outlined"),
            menu=tuple(str(item) for item in menu),
            details=bool(spec.get("details", False)),
        )

    def to_dict(self) -> dict[str, t.Any]:
        """Serialize to the dict format consumed by ``step_list.jsx``."""
        data: dict[str, t.Any] = {
            "label": self.label,
            "variant": self.variant,
        }
        if self.icon:
            data["icon"] = self.icon
        if self.menu:
            data["menu"] = list(self.menu)
        if self.details:
            data["details"] = True
        return data


@dataclass(frozen=True)
class Notice:
    """A status banner shown under a :class:`StepList` (or on its own with ``show_steps=False``).

    Attributes
    ----------
    title
        Short heading line.
    text
        Optional explanatory sentence.
    severity
        ``"info"``, ``"warning"`` or ``"error"``.
    details
        Optional technical details revealed by an action with ``details=True``.
    icon
        Optional Material icon name overriding the default icon for ``severity``.
    actions
        Optional buttons or menus (:class:`NoticeAction` or dicts).
    key
        Optional opaque identifier echoed back on action clicks so callers can
        ignore clicks from a notice that was replaced.
    """

    title: str
    text: str = ""
    severity: str = "info"
    details: str = ""
    icon: str = ""
    actions: tuple[NoticeAction, ...] = ()
    key: str = ""

    def __post_init__(self):
        if self.severity not in NOTICE_SEVERITIES:
            raise ValueError(f"Notice.severity must be one of {sorted(NOTICE_SEVERITIES)}, not {self.severity!r}.")

    @classmethod
    def coerce(cls, spec: Notice | t.Mapping[str, t.Any]) -> Notice:
        """Build a :class:`Notice` from an existing one or a dict."""
        if isinstance(spec, Notice):
            return spec
        if not isinstance(spec, t.Mapping):
            raise TypeError(f"A notice must be a Notice or dict, not {type(spec).__name__}.")
        actions = tuple(NoticeAction.coerce(a) for a in (spec.get("actions") or ()))
        return cls(
            title=str(spec.get("title") or ""),
            text=str(spec.get("text") or ""),
            severity=str(spec.get("severity") or "info"),
            details=str(spec.get("details") or ""),
            icon=str(spec.get("icon") or ""),
            actions=actions,
            key=str(spec.get("key") or ""),
        )

    def to_dict(self) -> dict[str, t.Any]:
        """Serialize to the dict format consumed by ``step_list.jsx``."""
        data: dict[str, t.Any] = {
            "severity": self.severity,
            "title": self.title,
        }
        if self.text:
            data["text"] = self.text
        if self.details:
            data["details"] = self.details
        if self.icon:
            data["icon"] = self.icon
        if self.actions:
            data["actions"] = [a.to_dict() for a in self.actions]
        if self.key:
            data["key"] = self.key
        return data


class StepList(CompiledComponent):
    """One run's steps as a compact work log, followed by its notices.

    Each entry in ``steps`` is a :class:`StepItem` or matching dict, and each
    entry in ``notices`` is a :class:`Notice` or matching dict. While
    ``status="running"`` and ``started`` is set, elapsed times tick live in
    the browser without server round-trips.

    With ``variant="log"`` the header reads "Working 0:04 · step 5" while
    running, in place of the summary, and "Worked for 4.9 s · 7 steps ·
    <summary>" when done. Opened, each step is one row that expands in place
    to its details, error, code or diff; collapsed, failed and denied steps
    stay pinned under the header with their reason.
    ``variant="summary"`` keeps the summary sentence with taller step rows.
    """

    summary = param.String(default="", doc="Summary sentence shown in the header, without the duration.")

    note = param.String(default="", doc="Short failure note shown beside the summary.")

    status = param.Selector(
        default="success",
        objects=["running", "success", "failed", "stopped"],
        doc="Overall status controlling the header icon and colour.",
    )

    open = param.Boolean(
        default=False,
        doc="Whether the step list is expanded. The browser syncs it back, so it can be watched like any parameter.",
    )

    started = param.Number(
        default=None,
        allow_None=True,
        doc="Server epoch seconds when the run started, used for the live timer while running.",
    )

    duration = param.Number(
        default=None,
        allow_None=True,
        doc="Elapsed wall time in seconds once the run has finished.",
    )

    clock = param.Number(
        default=0,
        doc="Server epoch seconds when the data was sent, to offset browser clock skew. Auto-filled when 0.",
    )

    steps = param.List(default=[], doc="The run's steps, each a StepItem or dict.")

    model_label = param.String(default="", doc="Footer summary of models and call count.")

    model_calls = param.List(default=[], doc="Lines revealed by clicking Show model calls.")

    show_trace = param.Boolean(default=False, doc="Whether to show the trace link button in the footer.")

    trace_label = param.String(default="Open trace", doc="Label of the footer trace button.")

    notices = param.List(default=[], doc="Notices shown below the step block, each a Notice or dict.")

    placeholder = param.Boolean(default=False, doc="Whether to show an animated answer placeholder below.")

    placeholder_text = param.String(
        default="The answer will appear here when it's ready",
        doc="Text shown in the answer placeholder while waiting.",
    )

    placeholder_icon = param.String(
        default="bar_chart",
        doc="Material icon name shown in the answer placeholder.",
    )

    show_steps = param.Boolean(default=True, doc="Whether to render the step block, or only notices.")

    variant = param.Selector(
        default="log",
        objects=["log", "summary"],
        doc="""
        ``"log"`` renders one compact row per step under a header with the run's
        time and step count. ``"summary"`` renders the summary sentence with a
        taller row per step and the step links below the list.""",
    )

    max_rows = param.Integer(
        default=6,
        bounds=(0, None),
        doc="""
        In the log variant, how many of the latest steps an opened list shows;
        earlier steps fold into an "N earlier steps" row, except failed and
        denied ones. 0 shows every step.""",
    )

    _bundle = DIST_PATH / "StepList.bundle.js"

    _esm = "step_list.jsx"

    def __init__(self, **params):
        params.setdefault("sizing_mode", "stretch_width")
        params.setdefault("margin", 0)
        super().__init__(**params)
        self._toggle_callbacks: list[Callable[[bool], t.Any]] = []
        self._action_callbacks: list[Callable[[str, dict[str, t.Any]], t.Any]] = []

    def _process_param_change(self, params: dict[str, t.Any]) -> dict[str, t.Any]:
        changed = dict(params)
        step_dicts: list[dict[str, t.Any]] | None = None
        if "steps" in changed:
            step_dicts = [StepItem.coerce(s).to_dict() for s in changed["steps"]]
            changed["steps"] = step_dicts
        if "notices" in changed:
            changed["notices"] = [Notice.coerce(n).to_dict() for n in changed["notices"]]
        if changed.get("clock", self.clock) == 0:
            has_live_timer = (
                changed.get("started", self.started) is not None
                or any(s.get("started") is not None for s in (step_dicts or ()))
            )
            if has_live_timer:
                changed["clock"] = time.time()
        return super()._process_param_change(changed)

    def on_toggle(self, callback: Callable[[bool], t.Any]) -> None:
        """Call ``callback(open)`` when the user expands or collapses the step list.

        Only user toggles call it; ``self.param.watch(fn, "open")`` also sees changes made from Python.
        """
        self._toggle_callbacks.append(callback)

    def on_action(self, callback: Callable[[str, dict[str, t.Any]], t.Any]) -> None:
        """Call ``callback(kind, msg)`` for ``"step_action"``, ``"trace"`` and ``"notice"`` events.

        - ``"step_action"`` carries ``{"type": "step_action", "step": <step_id>}``.
        - ``"trace"`` carries ``{"type": "trace"}``.
        - ``"notice"`` carries ``{"type": "notice", "notice": <index>, "action": <index>, "item": <index | None>, ...}``
          plus ``"key"`` when the notice has one.
        """
        self._action_callbacks.append(callback)

    def _handle_msg(self, msg: t.Any) -> None:
        if not isinstance(msg, dict):
            return
        kind = msg.get("type")
        if kind == "toggle":
            opened = bool(msg.get("open"))
            for callback in list(self._toggle_callbacks):
                callback(opened)
        elif kind == "trace":
            if not self.show_trace:
                return
            payload = {"type": "trace"}
            for callback in list(self._action_callbacks):
                callback("trace", payload)
        elif kind == "step_action":
            step_id = msg.get("step")
            if not isinstance(step_id, str):
                return
            steps = [StepItem.coerce(s) for s in self.steps]
            if not any(s.id == step_id and s.action_label for s in steps):
                return
            payload = {"type": "step_action", "step": step_id}
            for callback in list(self._action_callbacks):
                callback("step_action", payload)
        elif kind == "notice":
            notices = [Notice.coerce(n) for n in self.notices]
            notice_idx = msg.get("notice")
            if not _valid_index(notice_idx, len(notices)):
                return
            notice = notices[notice_idx]
            if notice.key and msg.get("key") != notice.key:
                return
            action_idx = msg.get("action")
            if not _valid_index(action_idx, len(notice.actions)):
                return
            action = notice.actions[action_idx]
            if action.details:
                return
            item_idx = msg.get("item")
            if action.menu:
                if not _valid_index(item_idx, len(action.menu)):
                    return
            elif item_idx is not None:
                return
            payload: dict[str, t.Any] = {
                "type": "notice",
                "notice": notice_idx,
                "action": action_idx,
                "item": item_idx,
            }
            if notice.key:
                payload["key"] = notice.key
            for callback in list(self._action_callbacks):
                callback("notice", payload)


__all__ = ["Notice", "NoticeAction", "StepItem", "StepList"]
