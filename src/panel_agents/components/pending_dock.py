"""
The approval or questions a chat waits on, docked on top of its composer.

``PendingDock`` shows the oldest pending ``ApprovalRequest`` or answerable
``QuestionRequest`` of a ``RunState``, one at a time with a "1 of N"
stepper, so what the run waits for cannot scroll out of view. The timeline
keeps one line per item, pointing at the dock while it waits and
recording the decision once made, see ``decision_record``.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any

import panel as pn
import panel_material_ui as pmui
import param
from panel.util import edit_readonly
from panel.viewable import Viewer

from .._labels import Labels, approval_labels
from ..security import _plain_typography
from ..state import ApprovalRequest, QuestionRequest, RunState
from .approval import ApprovalCard
from .question import QuestionCard

_Pending = ApprovalRequest | QuestionRequest

_ALLOW_FOR_CHAT = "Allow for this chat"


def _current_user() -> str | None:
    try:
        return pn.state.user
    except Exception:
        return None


def _clock(ts: float | None) -> str:
    return dt.datetime.fromtimestamp(ts).strftime("%H:%M") if ts is not None else ""


@dataclass(frozen=True)
class DecisionRecord:
    """
    One line saying what an approval or question waits for, or how it was
    settled, read from the request alone so replayed chats show the same.
    """

    verdict: str
    """E.g. "Approved", "Denied", "Asked", "Not decided" or "Waits for your OK"."""

    tone: str
    """``warning`` while pending, ``success``, ``error`` or ``neutral`` once settled."""

    detail: str = ""
    """The answers, the reason given, or why nobody decided."""

    who: str = ""
    """Who decided, or whom a pending item waits for."""

    when: str = ""
    """The time of the decision, as HH:MM."""


def requester_of(request: _Pending, state: RunState | None) -> str | None:
    """Who asked for the run the request belongs to, when the app recorded it."""
    return state.requester(request.run_id) if state is not None else None


def decision_record(request: _Pending, state: RunState | None = None, user: str | None = None) -> DecisionRecord:
    """
    The one-line record of ``request``. A pending request names whom it
    waits for: ``user`` themself ("your OK") unless the run was asked for
    by someone else.
    """
    when = _clock(request.resolved_at)
    if request.status == "pending":
        if isinstance(request, QuestionRequest) and not request.answerable:
            return DecisionRecord("Waits for the run's answerer", "warning")
        requester = requester_of(request, state)
        if requester is not None and requester != user:
            return DecisionRecord(f"Waits for {requester}", "warning", who=requester)
        verdict = "Waits for your OK" if isinstance(request, ApprovalRequest) else "Waits for your answer"
        return DecisionRecord(verdict, "warning")
    if request.actor in ("run", "timeout"):
        why = "the run stopped" if request.actor == "run" else "nobody decided in time"
        return DecisionRecord("Not decided", "neutral", why, when=when)
    who = request.user or ("the run's answerer" if request.actor == "answerer" else request.actor) or ""
    if isinstance(request, QuestionRequest):
        if request.status == "cancelled":
            return DecisionRecord("Skipped", "neutral", who=who, when=when)
        answers = " · ".join(
            f"{q.get('header') or q.get('question') or ''} → {', '.join(request.answer_for(q.get('header') or ''))}"
            for q in request.questions
        )
        return DecisionRecord("Asked", "success", answers, who=who, when=when)
    labels = approval_labels(None, request.labels)
    reason = f"“{request.reason}”" if request.reason else ""
    if request.status == "approved":
        verdict = labels["approved_edited"] if request.edited else labels["approved"]
        if request.for_chat:
            verdict = f"{verdict} for this chat"
        return DecisionRecord(verdict, "success", reason, who=who, when=when)
    return DecisionRecord(labels["denied"], "error", reason, who=who, when=when)


class PendingDock(Viewer):
    """
    The oldest approval or question a ``RunState`` waits on, with the
    controls deciding it, meant to sit on top of a chat's composer.

    Approvals show what the call does and its arguments (editable as in
    ``ApprovalCard``) above Deny and Approve, with "Allow for this chat"
    in a menu where the request's rule has ``allow_for_chat``. The text of
    ``reason_input``, e.g. the composer's own box, is sent as the reason.
    Questions show a ``QuestionCard``. Several waiting items are shown
    one at a time, oldest first, with a stepper.

    Only the person who asked for the run decides when ``requester_only``
    is set and the run records who asked; anyone else, and anyone the
    ``can_approve`` or ``can_answer`` hooks refuse, sees the item without
    its controls.
    """

    state = param.ClassSelector(class_=RunState, constant=True, doc="The RunState whose pending items are shown.")

    can_approve = param.Callable(default=None, allow_None=True, doc="""
        Permission hook ``(request, user) -> bool`` for approvals.""")

    can_answer = param.Callable(default=None, allow_None=True, doc="""
        Permission hook ``(request, user) -> bool`` for questions.""")

    requester_only = param.Boolean(default=True, doc="""
        Whether only the person who asked for the run may decide, when the
        run records who that was (``RunInfo.user``). Turn it off where
        others decide, e.g. a rule whose ``approvers`` are admins.""")

    user = param.String(default=None, allow_None=True, doc="""
        User recorded on decisions. Defaults to pn.state.user.""")

    labels = Labels(default=None, allow_None=True, doc="""
        Wording of the decision actions, see ``ApprovalCard.labels``.""")

    tool_labels = param.Dict(default={}, doc="""
        What each tool does in the user's words, by tool name, as a string
        or a callable of the call's arguments, e.g. ``{"post": "Post to
        Slack"}``; the dock asks "Post to Slack?" and names the tool below.""")

    reason_input = param.Parameter(default=None, allow_refs=False, doc="""
        A text input whose text is sent as the reason with a decision and
        cleared after it, e.g. the composer's box.""")

    index = param.Integer(default=0, bounds=(0, None), doc="""
        Position of the item shown among ``pending``, oldest first.""")

    pending = param.List(default=[], constant=True, doc="""
        The approvals and answerable questions waiting, oldest first.""")

    def __init__(self, state: RunState | None = None, **params):
        if state is not None:
            params["state"] = state
        super().__init__(**params)
        self._icon = pmui.Typography("", variant="subtitle2", margin=(0, 6, 0, 0), css_classes=["pending-dock-icon"],
                                     sx={"fontFamily": "Material Icons", "color": "warning.main", "lineHeight": 1})
        self._title = _plain_typography("", variant="subtitle2", margin=0, sx={"fontWeight": 600, "minWidth": 0})
        self._tool = _plain_typography(
            "", variant="caption", color="text.secondary", margin=(0, 0, 0, 22), css_classes=["pending-dock-tool"],
            sx={"fontFamily": "ui-monospace, SFMono-Regular, Menlo, monospace", "overflowWrap": "anywhere"},
        )
        self._counter = pmui.Typography("", variant="caption", color="text.secondary", margin=(0, 4), css_classes=["pending-dock-counter"])
        self._previous = pmui.IconButton(icon="chevron_left", size="small", margin=0, description="Previous", on_click=lambda e: self.step(-1))
        self._next = pmui.IconButton(icon="chevron_right", size="small", margin=0, description="Next", on_click=lambda e: self.step(1))
        self._stepper = pmui.Row(self._counter, self._previous, self._next, margin=0, align="center", css_classes=["pending-dock-stepper"])
        self._header = pmui.FlexBox(
            pmui.FlexBox(
                pmui.Row(self._icon, self._title, margin=0, styles={"align-items": "center"}), self._tool,
                flex_direction="column", align_items="flex-start", margin=0, styles={"min-width": "0", "flex": "1 1 auto"},
            ),
            self._stepper, flex_wrap="nowrap", align_items="center", justify_content="space-between",
            sizing_mode="stretch_width", margin=(0, 0, 2, 0),
        )
        self._body = pmui.Column(sizing_mode="stretch_width", margin=0, styles={"max-height": "40vh", "overflow-y": "auto"})
        self._hint = _plain_typography("", variant="caption", color="text.secondary", margin=(0, 4), css_classes=["pending-dock-hint"])
        self._deny = pmui.Button(color="error", variant="text", size="small", margin=(0, 2), on_click=lambda e: self.deny(),
                                 css_classes=["pending-dock-deny"])
        self._approve = pmui.Button(color="primary", variant="contained", size="small", disable_elevation=True, margin=(0, 2),
                                    on_click=lambda e: self.approve(), css_classes=["pending-dock-approve"])
        self._more = pmui.MenuButton(
            items=[{"label": _ALLOW_FOR_CHAT, "icon": "done_all"}], icon="more_horiz", label="", variant="text", size="small",
            margin=(0, 2), description="More decisions", css_classes=["pending-dock-more"],
            sx={"minWidth": "32px", "& .MuiButton-endIcon": {"display": "none"}, "& .MuiButton-startIcon": {"margin": 0}},
        )
        self._more.on_click(self._on_more)
        self._buttons = pmui.Row(self._deny, self._approve, self._more, margin=0, align="center", styles={"flex-shrink": "0"})
        self._error = pmui.Alert(object="", severity="error", visible=False, sizing_mode="stretch_width", margin=(4, 0))
        self._footer = pmui.FlexBox(
            self._hint, self._buttons, flex_wrap="wrap", align_items="center", justify_content="space-between", gap="4px",
            sizing_mode="stretch_width", margin=(4, 0, 0, 0),
        )
        self._layout = pmui.Paper(
            self._header, self._body, self._error, self._footer, variant="outlined", sizing_mode="stretch_width", margin=0,
            css_classes=["pending-dock"], visible=False,
        )
        self._cards: dict[str, Any] = {}
        self._shown: _Pending | None = None
        self._watcher = None
        self.state.param.watch(self._refresh, ["pending_approvals", "pending_questions"])
        self._refresh()

    def __panel__(self):
        return self._layout

    @property
    def current(self) -> _Pending | None:
        """The item shown, or None when nothing waits."""
        return self.pending[self.index] if self.pending else None

    @property
    def card(self) -> ApprovalCard | QuestionCard | None:
        """The card showing the current item."""
        current = self.current
        return self._card_for(current) if current is not None else None

    @property
    def current_user(self) -> str | None:
        return self.user if self.user is not None else _current_user()

    @property
    def permitted(self) -> bool:
        """Whether the current user may decide the item shown."""
        card = self.card
        return card is not None and card.permitted

    def _requested_by(self, request: _Pending, user: str | None) -> bool:
        requester = requester_of(request, self.state)
        return not self.requester_only or requester is None or requester == user

    def _may_approve(self, request: ApprovalRequest, user: str | None) -> bool:
        return self._requested_by(request, user) and (self.can_approve is None or bool(self.can_approve(request, user)))

    def _may_answer(self, request: QuestionRequest, user: str | None) -> bool:
        return self._requested_by(request, user) and (self.can_answer is None or bool(self.can_answer(request, user)))

    def step(self, delta: int):
        """Show the next (1) or previous (-1) waiting item."""
        if self.pending:
            self.index = (self.index + delta) % len(self.pending)

    def approve(self, for_chat: bool = False) -> bool:
        """Approve the approval shown, with the reason typed; returns whether it was resolved."""
        return self._decide(True, for_chat)

    def deny(self) -> bool:
        """Deny the approval shown, with the reason typed; returns whether it was resolved."""
        return self._decide(False)

    def _decide(self, approved: bool, for_chat: bool = False) -> bool:
        card = self.card
        if not isinstance(card, ApprovalCard):
            return False
        if not self.permitted:
            self._show_error(self._waiting_text(self.current) or card._policy_text(card.resolved_labels))
            return False
        reason = self._reason()
        done = card.approve(reason, for_chat) if approved else card.deny(reason)
        self._show_error("" if done else card.error)
        if done and self.reason_input is not None:
            with edit_readonly(self.reason_input):
                self.reason_input.param.update(value_input="")
        return done

    def _reason(self) -> str:
        widget = self.reason_input
        if widget is None:
            return ""
        return (getattr(widget, "value_input", None) or getattr(widget, "value", None) or "").strip()

    def _on_more(self, event):
        item = getattr(event, "new", event)
        if isinstance(item, dict) and item.get("label") == _ALLOW_FOR_CHAT:
            self.approve(for_chat=True)

    def _show_error(self, message: str):
        self._error.param.update(object=message, visible=bool(message))

    def _card_for(self, request: _Pending):
        card = self._cards.get(request.tool_call_id)
        if card is not None and card.request is request:
            return card
        waiting = {"policy_message": text} if (text := self._waiting_text(request)) else {}
        if isinstance(request, ApprovalRequest):
            params = {"can_approve": self._may_approve, "user": self.user, "embedded": True, "show_actions": False, **waiting}
            if self.labels is not None:
                params["labels"] = self.labels
            card = ApprovalCard(request, self.state, **params)
        else:
            card = QuestionCard(
                request, self.state, can_answer=self._may_answer, user=self.user, embedded=True, show_title=False, **waiting,
            )
        self._cards[request.tool_call_id] = card
        return card

    def _waiting_text(self, request: _Pending) -> str | None:
        """What a person who may not decide reads when the requester rule, rather than a hook, refuses them."""
        requester = requester_of(request, self.state)
        if requester is not None and requester != self.current_user and self.requester_only:
            return f"Waiting for {requester}"
        return None

    @param.depends("can_approve", "can_answer", "user", "labels", "requester_only", watch=True)
    def _propagate(self):
        # The cards read the hooks when built; a half-made edit is worth less than a stale permission.
        for card in self._cards.values():
            if hasattr(card, "release"):
                card.release()
        self._cards.clear()
        self._shown = None
        self._render()

    def _refresh(self, *_):
        current = self.current
        items = [*self.state.pending_approvals, *(q for q in self.state.pending_questions if q.answerable)]
        items.sort(key=lambda r: r.requested_at if r.requested_at is not None else float("inf"))
        with param.edit_constant(self):
            self.pending = items
        live = {r.tool_call_id for r in items}
        for key in [k for k in self._cards if k not in live]:
            card = self._cards.pop(key)
            if hasattr(card, "release"):
                card.release()
        # Keep showing the same item while others arrive; after a decision, show the oldest left.
        index = next((i for i, r in enumerate(items) if r is current), 0)
        if self.index != index:
            self.index = index
        else:
            self._render()

    @param.depends("index", "tool_labels", watch=True)
    def _render(self):
        current = self.current
        self._layout.visible = current is not None
        if current is None:
            self._body.objects = []
            self._show_error("")
            self._shown = None
            return
        card = self._card_for(current)
        if current is not self._shown:
            self._show_error("")
            self._shown = current
        total = len(self.pending)
        self._stepper.visible = total > 1
        self._counter.object = f"{self.index + 1} of {total}"
        permitted = self.permitted
        if isinstance(current, ApprovalRequest):
            self._icon.object = "pan_tool"
            label = self._label(current)
            self._title.object = f"{label or current.tool_name}?"
            self._tool.param.update(object=current.tool_name, visible=bool(label))
            labels = card.resolved_labels
            self._deny.label, self._approve.label = labels["deny"], labels["approve_edited"] if card.is_edited else labels["approve"]
            self._more.visible = current.allow_for_chat
            self._hint.object = "What you type in the box is sent as the reason."
            self._footer.visible = permitted
            self._watch_card(card)
        else:
            self._tool.visible = False
            self._icon.object = "help"
            n = len(current.questions)
            self._title.object = "Question for you" if n < 2 else f"{n} questions for you"
            self._footer.visible = False
            self._watch_card(None)
        if self._body.objects != [card]:
            self._body.objects = [card]

    def _label(self, request: ApprovalRequest) -> str | None:
        label = self.tool_labels.get(request.tool_name)
        if callable(label):
            try:
                label = label(dict(request.args))
            except Exception:
                return None
        return label if isinstance(label, str) and label.strip() else None

    def _watch_card(self, card: ApprovalCard | None):
        if self._watcher is not None:
            self._watcher[0].param.unwatch(self._watcher[1])
            self._watcher = None
        if card is not None:
            self._watcher = (card, card.param.watch(lambda e: self._render(), ["edited_args", "editing"]))


__all__ = ["DecisionRecord", "PendingDock", "decision_record"]
