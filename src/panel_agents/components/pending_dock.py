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
import param
from panel.custom import JSComponent
from panel.util import edit_readonly
from panel.viewable import Viewer

from .._labels import Labels, approval_labels
from ..security import _escape_markdown, _plain_typography
from ..state import ApprovalRequest, QuestionRequest, RunState, _session_user
from .approval import ApprovalCard
from .question import QuestionCard
from .tool_call import resolve_label

_Pending = ApprovalRequest | QuestionRequest

_ALLOW_FOR_CHAT = "Allow for this chat"

_KEYS_ESM = """
// The dock's shortcuts, taken before the composer sees the key and only for keys typed in the dock's composer or,
// when it is the only dock waiting on the page, with nothing focused: Escape focuses Deny and Cmd/Ctrl+Enter approves; for questions 1-9 pick one of the options
// shown (unless the box holds a typed answer) and Enter moves on or sends. Every message names the item and step it
// was typed at, and held keys repeat nothing, so one keystroke never decides the item shown after it.
const scopeOf = (el) => {
  let node = el, dock = null
  while (node) {
    if (node.classList?.contains("agent-chat-composer")) return node
    if (!dock && node.classList?.contains("pending-dock")) dock = node
    node = node.parentNode || node.host
  }
  return dock
}

const deep = (root, selector) => {
  if (!root) return null
  const found = root.querySelector(selector) ?? (root.shadowRoot && deep(root.shadowRoot, selector))
  if (found) return found
  for (const node of root.querySelectorAll("*")) {
    const hit = node.shadowRoot && deep(node.shadowRoot, selector)
    if (hit) return hit
  }
  return null
}

const visible = (node) => !!node && node.isConnected && node.getClientRects().length > 0

const docks = (globalThis.__panelAgentsPendingDocks ??= new Set())

const isText = (node) => node?.tagName === "TEXTAREA" || (node?.tagName === "INPUT" && ["text", "search", ""].includes(node.type))

export function render({ model, el }) {
  const take = (e, msg) => {
    e.preventDefault()
    e.stopPropagation()
    if (msg && !e.repeat) model.send_msg({ ...msg, token: model.token })
  }
  const onKeydown = (e) => {
    const mode = model.mode
    if (!mode || e.isComposing) return
    const scope = scopeOf(el)
    const path = e.composedPath()
    const target = path[0]
    const idle = target === document.body || target === document.documentElement
    if (!idle && !(scope && path.includes(scope))) return
    // With nothing focused a key belongs to a dock only when it is the one dock on the page waiting for one.
    if (idle && [...docks].filter((dock) => dock.active()).length !== 1) return
    const plain = !e.metaKey && !e.ctrlKey && !e.altKey
    if (mode === "approval") {
      if (e.key === "Escape" && plain) {
        const deny = deep(scope ?? document, ".pending-dock-deny")
        const button = deny && (deep(deny, "button") ?? deny)
        if (button) { take(e); button.focus() }
      } else if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
        take(e, { key: "approve" })
      }
      return
    }
    const typing = isText(target)
    if (e.key === "Enter" && plain && !e.shiftKey && (typing || idle)) {
      take(e, { key: "enter", text: typing ? target.value : null })
    } else if (/^[1-9]$/.test(e.key) && Number(e.key) <= model.options && plain && !(typing && target.value)) {
      take(e, { key: "pick", number: Number(e.key) })
    }
  }
  const entry = { active: () => !!model.mode && visible(scopeOf(el) ?? el) }
  docks.add(entry)
  window.addEventListener("keydown", onKeydown, true)
  model.on("remove", () => {
    docks.delete(entry)
    window.removeEventListener("keydown", onKeydown, true)
  })
}
"""


class PendingDockKeys(JSComponent):
    """The keyboard shortcuts of a ``PendingDock``, sent to it as messages."""

    mode = param.Selector(default="", objects=["", "approval", "question"])

    token = param.String(default="", doc="Names the item and question step shown; keys typed at another are ignored.")

    options = param.Integer(default=0, doc="How many options the question shown has, which 1-9 pick from.")

    _esm = _KEYS_ESM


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
        requester = state.requester(request.run_id) if state is not None else None
        if requester is not None and requester != user:
            return DecisionRecord(f"Waits for {requester}", "warning", who=requester)
        verdict = "Waits for your OK" if isinstance(request, ApprovalRequest) else "Waits for your answer"
        return DecisionRecord(verdict, "warning")
    # Only an item closed without a decision reads "Not decided": a run's answerer or reviewer may still have decided it.
    if request.status in ("denied", "cancelled") and request.actor in ("run", "timeout"):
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
    in a menu where the request can be approved for the chat (see
    ``ApprovalRule.allow_for_chat``). The text of ``reason_input``, e.g.
    the composer's own box, is sent as the reason. Questions show a
    ``QuestionCard`` asking one question at a time. Several waiting items
    are shown one at a time, oldest first, with a stepper.

    Who may decide follows ``RunState.decided_by``, the runner's policy
    and the ``can_approve`` or ``can_answer`` hooks; anyone else sees the
    item without its controls.
    """

    state = param.ClassSelector(class_=RunState, constant=True, doc="The RunState whose pending items are shown.")

    can_approve = param.Callable(default=None, allow_None=True, doc="""
        Permission hook ``(request, user) -> bool`` for approvals.""")

    can_answer = param.Callable(default=None, allow_None=True, doc="""
        Permission hook ``(request, user) -> bool`` for questions.""")

    kinds = param.ListSelector(default=["approval", "question"], objects=["approval", "question"], doc="""
        Which waiting items the dock shows; the others are left to the
        timeline's cards, e.g. where an app renders them itself.""")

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

    deciding = param.String(default=None, allow_None=True, constant=True, doc="""
        The ``tool_call_id`` of the approval shown when the current user
        may decide it, so ``reason_input`` holds its reason; None otherwise.""")

    answering = param.String(default=None, allow_None=True, constant=True, doc="""
        The ``tool_call_id`` of the questions shown when the current user
        may answer them and ``reason_input`` is set, which then holds the
        typed answer ("Other") of the question shown; None otherwise.""")

    def __init__(self, state: RunState | None = None, **params):
        if state is not None:
            params["state"] = state
        super().__init__(**params)
        self._icon = pn.ui.Typography("", variant="subtitle2", margin=(0, 6, 0, 0), css_classes=["pending-dock-icon"],
                                      sx={"fontFamily": "Material Icons", "color": "warning.main", "lineHeight": 1})
        self._title = _plain_typography("", variant="subtitle2", margin=0, sx={"fontWeight": 600, "minWidth": 0})
        self._tool = _plain_typography(
            "", variant="caption", color="text.secondary", margin=(0, 0, 0, 22), css_classes=["pending-dock-tool"],
            sx={"fontFamily": "ui-monospace, SFMono-Regular, Menlo, monospace", "overflowWrap": "anywhere"},
        )
        self._counter = pn.ui.Typography("", variant="caption", color="text.secondary", margin=(0, 4), css_classes=["pending-dock-counter"])
        self._previous = pn.ui.IconButton(icon="chevron_left", size="small", margin=0, description="Previous", on_click=lambda e: self.step(-1))
        self._next = pn.ui.IconButton(icon="chevron_right", size="small", margin=0, description="Next", on_click=lambda e: self.step(1))
        self._stepper = pn.ui.Row(self._counter, self._previous, self._next, margin=0, align="center", css_classes=["pending-dock-stepper"])
        self._header = pn.ui.FlexBox(
            pn.ui.FlexBox(
                pn.ui.Row(self._icon, self._title, margin=0, styles={"align-items": "center"}), self._tool,
                flex_direction="column", align_items="flex-start", margin=0, styles={"min-width": "0", "flex": "1 1 auto"},
            ),
            self._stepper, flex_wrap="nowrap", align_items="center", justify_content="space-between",
            sizing_mode="stretch_width", margin=(0, 0, 2, 0),
        )
        self._body = pn.ui.Column(sizing_mode="stretch_width", margin=0, styles={"max-height": "40vh", "overflow-y": "auto"})
        self._hint = _plain_typography(
            "What you type in the box is sent as the reason.", variant="caption", color="text.secondary", margin=(0, 4),
            css_classes=["pending-dock-hint"],
        )
        self._buttons = pn.ui.Row(margin=0, align="center", styles={"flex-shrink": "0"})
        self._error = pn.ui.Alert(object="", severity="error", visible=False, sizing_mode="stretch_width", margin=(4, 0))
        self._footer = pn.ui.FlexBox(
            self._hint, self._buttons, flex_wrap="wrap", align_items="center", justify_content="space-between", gap="4px",
            sizing_mode="stretch_width", margin=(4, 0, 0, 0),
        )
        self._keys = PendingDockKeys(width=0, height=0, margin=0, styles={"position": "absolute"})
        self._keys.on_msg(self._on_key)
        self._layout = pn.ui.Paper(
            self._header, self._body, self._error, self._footer, self._keys, variant="outlined", sizing_mode="stretch_width",
            margin=0, css_classes=["pending-dock"], visible=False,
        )
        self._cards: dict[str, ApprovalCard | QuestionCard] = {}
        self._actions: dict[str, tuple[Any, ...]] = {}
        self._shown: _Pending | None = None
        self._watcher = None
        self._generation = 0
        self._key_target: tuple[Any, ...] | None = None
        self._key_refs: tuple[Any, ...] = ()
        self.state.param.watch(self._refresh, ["pending_approvals", "pending_questions"])
        self.state.param.watch(lambda e: self._propagate(), ["decided_by"])
        self._refresh()

    def __panel__(self):
        return self._layout

    @property
    def current(self) -> _Pending | None:
        """The item shown, or None when nothing waits."""
        pending = self.pending
        return pending[self.index] if 0 <= self.index < len(pending) else None

    @property
    def card(self) -> ApprovalCard | QuestionCard | None:
        """The card showing the current item."""
        current = self.current
        return self._card_for(current) if current is not None else None

    @property
    def current_user(self) -> str | None:
        return self.user if self.user is not None else _session_user()

    @property
    def permitted(self) -> bool:
        """Whether the current user may decide the item shown."""
        card = self.card
        return card is not None and card.permitted

    def step(self, delta: int):
        """Show the next (1) or previous (-1) waiting item."""
        if self.pending:
            self.index = (self.index + delta) % len(self.pending)

    def approve(self, for_chat: bool = False) -> bool:
        """Approve the approval shown, with the reason typed; returns whether it was resolved."""
        current = self.current
        return current is not None and self._decide(current, True, for_chat)

    def deny(self) -> bool:
        """Deny the approval shown, with the reason typed; returns whether it was resolved."""
        current = self.current
        return current is not None and self._decide(current, False)

    @property
    def typed(self) -> str:
        """The typed answer of the question shown, while ``answering``."""
        card = self.card
        return card.current_field.typed if self.answering is not None and isinstance(card, QuestionCard) else ""

    def type_other(self, text: str):
        """Take ``text`` as the typed answer of the question shown, while ``answering``."""
        card = self.card
        if self.answering is not None and isinstance(card, QuestionCard):
            card.type_current(text)

    def enter(self, text: str | None = None) -> bool:
        """What Enter does while ``answering``: show the next question, or send the answers on the last."""
        card = self.card
        if self.answering is None or not isinstance(card, QuestionCard):
            return False
        if text is not None:
            self.type_other(text)
        return card.advance()

    def _on_key(self, event):
        msg = event.data if isinstance(event.data, dict) else {}
        if msg.get("token") != self._keys.token:
            return
        key, card = msg.get("key"), self.card
        if key == "approve" and self.deciding is not None:
            self.approve()
        elif key == "enter":
            text = msg.get("text")
            self.enter(text if isinstance(text, str) else None)
        elif key == "pick" and self.answering is not None and isinstance(card, QuestionCard) and isinstance(msg.get("number"), int):
            card.pick_index(msg["number"])

    def _decide(self, request: ApprovalRequest, approved: bool, for_chat: bool = False) -> bool:
        # Controls belong to one request object: a late click must not decide another shown now, even under the same id.
        current = self.current
        if (current is None or current is not request or self._shown is not request or current.status != "pending"
                or self.state.approvals.get(request.tool_call_id) is not request):
            self._show_error("That request was already decided or is no longer shown.")
            return False
        card = self._card_for(current)
        if not isinstance(card, ApprovalCard) or not card.permitted:
            return False
        self._show_error("")
        widget = self.reason_input
        reason = self._reason()
        # Cleared first: deciding moves on to the next item, whose own reason the box may then hold.
        if widget is not None:
            _set_input(widget, "")
        done = card.approve(reason, for_chat) if approved else card.deny(reason)
        if not done and widget is not None and not self._reason():
            _set_input(widget, reason)
        return done

    def _reason(self) -> str:
        widget = self.reason_input
        if widget is None:
            return ""
        return (getattr(widget, "value_input", None) or getattr(widget, "value", None) or "").strip()

    def _show_error(self, message: str):
        self._error.param.update(object=_escape_markdown(message), visible=bool(message))

    def _card_for(self, request: _Pending):
        card = self._cards.get(request.tool_call_id)
        if card is not None and card.request is request:
            return card
        if isinstance(request, ApprovalRequest):
            params = {"can_approve": self.can_approve, "user": self.user, "embedded": True, "show_actions": False}
            if self.labels is not None:
                params["labels"] = self.labels
            card = ApprovalCard(request, self.state, **params)
        else:
            card = QuestionCard(
                request, self.state, can_answer=self.can_answer, user=self.user, embedded=True, show_title=False,
                one_at_a_time=True, composer_text=self.reason_input is not None,
            )
            card.on_typed = lambda text: self._show_typed(request, text)
            card.param.watch(lambda e: self._sync_keys(), ["question_index"])
            # Only while shown: a hidden card's late Send or Skip must not answer it.
            card._active = lambda: self._shown is request and self.current is request
        old = self._cards.get(request.tool_call_id)
        if old is not None:
            old.release()
        self._cards[request.tool_call_id] = card
        return card

    def _actions_for(self, request: ApprovalRequest, card: ApprovalCard) -> tuple[Any, ...]:
        """Deny, Approve and the menu of ``request``, made for it alone so a stale click names it."""
        key = request.tool_call_id
        if (entry := self._actions.get(key)) is not None and entry[0] is request:
            return entry[1]
        deny = pn.ui.Button(
            color="error", variant="text", size="small", margin=(0, 2), css_classes=["pending-dock-deny"],
            on_click=lambda e: self._decide(request, False),
        )
        approve = pn.ui.Button(
            color="primary", variant="contained", size="small", disable_elevation=True, margin=(0, 2),
            css_classes=["pending-dock-approve"], on_click=lambda e: self._decide(request, True),
        )
        more = pn.ui.MenuButton(
            items=[{"label": _ALLOW_FOR_CHAT, "icon": "done_all"}], icon="more_horiz", label="", variant="text", size="small",
            margin=(0, 2), description="More decisions", css_classes=["pending-dock-more"],
            sx={"minWidth": "32px", "& .MuiButton-endIcon": {"display": "none"}, "& .MuiButton-startIcon": {"margin": 0}},
        )

        def on_more(event):
            item = getattr(event, "new", event)
            if isinstance(item, dict) and item.get("label") == _ALLOW_FOR_CHAT:
                self._decide(request, True, for_chat=True)

        more.on_click(on_more)
        actions = (deny, approve, more)
        self._actions[key] = (request, actions)
        return actions

    @param.depends("can_approve", "can_answer", "user", "labels", watch=True)
    def _propagate(self):
        # The approval cards read the hooks when built; a half-made edit is worth less than a stale permission. A
        # question still permitted keeps its card, so its answers stay in step with the typed answer in the box.
        kept = []
        for key, card in self._cards.items():
            if isinstance(card, QuestionCard):
                card.param.update(can_answer=self.can_answer, user=self.user)
                if card.permitted:
                    kept.append(key)
        self._release([k for k in self._cards if k not in kept])
        self._shown = None
        self._render()

    def _release(self, keys):
        for key in keys:
            card = self._cards.pop(key, None)
            if card is not None:
                card.release()
                card._active = lambda: False
            self._actions.pop(key, None)

    @param.depends("kinds", watch=True)
    def _refresh(self, *_):
        current = self.current
        kinds = self.kinds
        items = [
            *(self.state.pending_approvals if "approval" in kinds else []),
            *(q for q in self.state.pending_questions if q.answerable and "question" in kinds),
        ]
        items.sort(key=lambda r: r.requested_at if r.requested_at is not None else float("inf"))
        # Keep showing the same item while others arrive; after a decision, show the oldest left.
        index = next((i for i, r in enumerate(items) if r is current), 0)
        live = {r.tool_call_id: r for r in items}
        self._release([k for k, c in self._cards.items() if live.get(k) is not c.request])
        self._actions = {k: a for k, a in self._actions.items() if live.get(k) is a[0]}
        with param.edit_constant(self):
            self.param.update(pending=items, index=index)
        self._render()

    @param.depends("index", "tool_labels", watch=True)
    def _render(self):
        current = self.current
        self._layout.visible = current is not None
        if current is None:
            self._body.objects = []
            self._buttons.objects = []
            self._show_error("")
            self._shown = None
            self._watch_card(None)
            self._set_deciding(None)
            return
        card = self._card_for(current)
        if current is not self._shown:
            self._show_error("")
            self._shown = current
        total = len(self.pending)
        self._stepper.visible = total > 1
        self._counter.object = f"{self.index + 1} of {total}"
        permitted = card.permitted
        if isinstance(current, ApprovalRequest):
            self._icon.object = "pan_tool"
            label = resolve_label(self.tool_labels.get(current.tool_name), current.args)
            self._title.object = f"{label or current.tool_name}?"
            self._tool.param.update(object=current.tool_name, visible=bool(label))
            labels = card.resolved_labels
            deny, approve, more = self._actions_for(current, card)
            deny.label, approve.label = labels["deny"], labels["approve_edited"] if card.is_edited else labels["approve"]
            more.visible = current.allow_for_chat and not card.is_edited
            if self._buttons.objects != [deny, approve, more]:
                self._buttons.objects = [deny, approve, more]
            self._footer.visible = permitted
            self._watch_card(card)
        else:
            self._tool.visible = False
            self._icon.object = "help"
            n = len(current.questions)
            self._title.object = "Question for you" if n < 2 else f"{n} questions for you"
            self._buttons.objects = []
            self._footer.visible = False
            self._watch_card(None)
        if self._body.objects != [card]:
            self._body.objects = [card]
        approval = isinstance(current, ApprovalRequest)
        self._set_deciding(
            current.tool_call_id if approval and permitted else None,
            current.tool_call_id if not approval and permitted and self.reason_input is not None else None,
        )

    def _show_typed(self, request: QuestionRequest, text: str):
        if self.answering == request.tool_call_id and self.current is request and self._reason() != text:
            _set_input(self.reason_input, text)

    def _set_deciding(self, key: str | None, answering: str | None = None):
        if self.deciding != key or self.answering != answering:
            with param.edit_constant(self):
                self.param.update(deciding=key, answering=answering)
        self._keys.mode = "approval" if key is not None else "question" if answering is not None else ""
        self._sync_keys()

    def _sync_keys(self):
        current, card = self.current, self.card
        step = card.question_index if isinstance(card, QuestionCard) else None
        target = (id(current), id(card), step, self._keys.mode)
        if target != self._key_target:
            # The objects are kept so their ids are not reused while they name the target.
            self._key_target, self._key_refs = target, (current, card)
            self._generation += 1
        field = card.current_field if isinstance(card, QuestionCard) and card._fields else None
        options = len(field.options) if field is not None and field.choices is not None else 0
        self._keys.param.update(token=str(self._generation), options=options)

    def _watch_card(self, card: ApprovalCard | None):
        if self._watcher is not None:
            if self._watcher[0] is card:
                return
            self._watcher[0].param.unwatch(self._watcher[1])
            self._watcher = None
        if card is not None:
            self._watcher = (card, card.param.watch(lambda e: self._render(), ["edited_args", "editing"]))


def _set_input(widget, text: str):
    with edit_readonly(widget):
        widget.param.update(value_input=text)


__all__ = ["DecisionRecord", "PendingDock", "decision_record"]
