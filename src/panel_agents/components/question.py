"""
A card answering the clarifying questions an agent asks mid-run.

An adapter emits ``QuestionAsked`` and waits for the matching
``QuestionAnswered``, which the card produces through
``RunState.answer_question`` or ``RunState.cancel_question``. The
questions and options are model output and are always shown as plain
text. Everything a resolved card displays is read from the
``QuestionRequest``, so replayed sessions render the same.
"""

from __future__ import annotations

import datetime as dt
import html
from typing import Any

import panel as pn
import panel_material_ui as pmui
import param
from panel.util import edit_readonly
from panel.viewable import Viewer

from ..security import _escape_markdown, _plain_typography, inert_markdown
from ..state import QuestionRequest, RunState


def _current_user() -> str | None:
    try:
        return pn.state.user
    except Exception:
        return None


def _format_time(ts: float | None) -> str:
    return dt.datetime.fromtimestamp(ts).strftime("%H:%M:%S") if ts is not None else ""


class _Field:
    """The inputs answering one question: its options, and a typed answer when allowed."""

    def __init__(self, question: dict[str, Any], allow_custom: bool, on_change, own_text: bool = True):
        self.question = question
        self.header = question.get("header") or ""
        options = [o.get("label") or "" for o in question.get("options") or []]
        self._labels = options
        self.choices = None
        if options:
            group = pmui.CheckBoxGroup if question.get("multi_select") else pmui.RadioBoxGroup
            self.choices = group(
                options=options, inline=False, margin=(0, 4), sizing_mode="stretch_width", css_classes=["question-choices"],
            )
            if not question.get("multi_select"):
                # A radio group falls back to its first option; nothing is picked until the person does.
                # pmui has no public option for an unselected group yet, so this sets its private flag.
                self.choices._allows_none = True
                self.choices.value = None
        self.text = None
        # Without a box of its own the field takes what is typed elsewhere, e.g. the chat's composer.
        self.typeable = allow_custom or not options
        self.typed = ""
        if self.typeable and own_text:
            self.text = pmui.TextAreaInput(
                label="Your answer" if not options else "Other", placeholder="Type an answer" if not options else "Type your own answer",
                rows=1, auto_grow=True, max_rows=6, size="small", sizing_mode="stretch_width", margin=(4, 4),
                css_classes=["question-text"],
            )
        if self.choices is not None:
            self.choices.param.watch(self._picked, "value")
        if self.text is not None:
            self.text.param.watch(self._typed, "value_input")
        self._on_change = on_change

    def _picked(self, event):
        # Options and a typed answer exclude each other.
        if event.new and self.text is not None and self.text.value_input:
            self._set_text("")
        if event.new and self.typed:
            self.typed = ""
        self._on_change(self, bool(event.new))

    def set_typed(self, text: str):
        """The answer typed outside the field, which replaces any picked option."""
        if not self.typeable or text == self.typed:
            return
        self.typed = text
        if text and self.choices is not None and self.choices.value:
            self.choices.value = [] if isinstance(self.choices.value, list) else None
        self._on_change(self, False)

    def _set_text(self, text: str):
        with edit_readonly(self.text):
            self.text.param.update(value=text, value_input=text)

    def _typed(self, event):
        if event.new and self.choices is not None and self.choices.value:
            self.choices.value = [] if isinstance(self.choices.value, list) else None
        self._on_change(self, False)

    @property
    def options(self) -> list[str]:
        return list(self._labels)

    @property
    def answer(self) -> dict[str, Any] | None:
        typed = ((self.text.value_input or "") if self.text is not None else self.typed).strip()
        if typed:
            return {"header": self.header, "custom_answer": typed}
        value = self.choices.value if self.choices is not None else None
        selected = list(value) if isinstance(value, list) else ([value] if value else [])
        return {"header": self.header, "selected": selected} if selected else None

    def view(self, numbered: bool, numbered_options: bool = False) -> pn.ui.Column:
        items = []
        if numbered and self.header:
            items.append(_plain_typography(self.header, variant="overline", color="text.secondary", margin=(0, 4)))
        items.append(_plain_typography(
            self.question.get("question") or self.header, variant="body1", margin=(0, 4, 4, 4),
            sx={"whiteSpace": "pre-wrap", "overflowWrap": "anywhere"},
        ))
        if self.choices is not None:
            if numbered_options:
                self.choices.options = {f"{i}. {o}" if i < 10 else o: o for i, o in enumerate(self.options, 1)}
            items.append(self.choices)
            details = [o for o in self.question.get("options") or [] if o.get("description")]
            if details:
                text = "\n\n".join(f"**{_escape_markdown(o['label'])}**: {_escape_markdown(o['description'])}" for o in details)
                items.append(pmui.Typography(
                    text, variant="caption", color="text.secondary", margin=(0, 4, 4, 30),
                    plugins=[inert_markdown], disable_math=True,
                ))
        if self.text is not None:
            items.append(self.text)
        return pmui.Column(*items, sizing_mode="stretch_width", margin=(0, 0, 8, 0), css_classes=["question-field"])


class QuestionCard(Viewer):
    """
    Card for the questions an agent asked the person, e.g. through
    pydantic-ai-harness's ``AskUser``.

    Each question shows its options, picked with radio buttons or, when
    several may be picked, checkboxes; a typed answer can replace them
    unless ``allow_custom`` is False, and is the only answer to a question
    without options. Sending calls ``RunState.answer_question`` and
    skipping ``RunState.cancel_question``; once resolved the card
    collapses into the questions with their answers.
    """

    request = param.ClassSelector(class_=QuestionRequest, doc="The questions to answer.")

    state = param.ClassSelector(class_=RunState, doc="The RunState the questions belong to.")

    allow_custom = param.Boolean(default=True, constant=True, doc="""
        Whether a typed answer may replace the options of a question.""")

    user = param.String(default=None, allow_None=True, doc="""
        User recorded on the answer. Defaults to pn.state.user.""")

    embedded = param.Boolean(default=False, doc="""
        Whether the card is embedded inside another card such as ``ToolCallCard``,
        which drops its outer border.""")

    show_title = param.Boolean(default=True, constant=True, doc="""
        Whether the form starts with "Question for you", e.g. off where the
        host, such as ``PendingDock``, titles it already.""")

    one_at_a_time = param.Boolean(default=False, constant=True, doc="""
        Whether several questions are asked one after another, with Back
        and Next, rather than all at once; Send follows the last.""")

    question_index = param.Integer(default=0, bounds=(0, None), doc="""
        The question shown when ``one_at_a_time`` is set.""")

    composer_text = param.Boolean(default=False, constant=True, doc="""
        Whether the typed answer ("Other") of the question shown comes from
        a box outside the card, e.g. the chat's composer, through
        ``type_current``, rather than from a box per question. Options are
        then numbered for picking with the 1-9 keys.""")

    readonly = param.Boolean(default=False, constant=True, doc="""
        Whether pending questions are shown without the inputs answering
        them, e.g. in a view of the run rather than the chat.""")

    redacted = param.Boolean(default=False, constant=True, doc="""
        Whether to hide the questions and answers, showing only whether
        they were answered.""")

    can_answer = param.Callable(default=None, allow_None=True, doc="""
        Permission hook called as can_answer(request, user). When it returns
        False the questions are shown read-only with policy_message.""")

    policy_message = param.String(default="You are not permitted to answer these questions.", doc="""
        Explanation shown when can_answer or the runner's own hook refuses the current user.""")

    error = param.String(default="", doc="Message explaining why the last answer was refused.")

    def __init__(self, request: QuestionRequest | None = None, state: RunState | None = None, **params):
        if request is not None:
            params["request"] = request
        if state is not None:
            params["state"] = state
        super().__init__(**params)
        questions = self.request.questions
        self._fields = [_Field(q, self.allow_custom, self._on_field_change, own_text=not self.composer_text) for q in questions]
        # Set by a host showing the card among others: whether the card is the one shown, so a late click elsewhere is refused.
        self._active = None
        # Set by a host owning the typed answer's box: called with the text that box should show.
        self.on_typed = None
        self._send = pmui.Button(
            label="Send answer" if len(questions) < 2 else "Send answers", color="primary", variant="contained",
            size="small", disable_elevation=True, margin=(4, 4), on_click=lambda e: self.submit(), sx={"whiteSpace": "nowrap"},
            css_classes=["question-send"],
        )
        self._skip = pmui.Button(
            label="Skip", color="primary", variant="text", size="small", margin=(4, 4),
            on_click=lambda e: self.cancel(), css_classes=["question-skip"],
        )
        self._back = pn.ui.Button(
            label="Back", variant="text", size="small", margin=(4, 4), css_classes=["question-back"],
            on_click=lambda e: self.step(-1),
        )
        self._next = pn.ui.Button(
            label="Next", color="primary", variant="contained", size="small", disable_elevation=True, margin=(4, 4),
            on_click=lambda e: self.step(1), css_classes=["question-next"],
        )
        self._step_count = pn.ui.Typography(
            "", variant="caption", color="text.secondary", margin=(4, 4), css_classes=["question-step-count"],
        )
        self._views: list = []
        self._error = pmui.Alert(object="", severity="error", visible=False, sizing_mode="stretch_width", margin=(4, 4))
        self._title = pmui.Row(
            pmui.Typography("Question for you" if len(questions) < 2 else f"{len(questions)} questions for you",
                            variant="subtitle2", margin=(0, 4), sx={"fontWeight": 600}),
            sizing_mode="stretch_width", margin=(0, 0, 6, 0),
        )
        self._layout = pmui.Paper(sizing_mode="stretch_width", margin=(6, 0), css_classes=["question-card"])
        # Built once and shown or hidden: a question becoming answerable right after it is asked must not swap the
        # card's children twice in a row, which the browser can drop.
        self._form: pmui.Column | None = None
        self._notice = _plain_typography("", variant="caption", color="text.secondary", margin=(4, 2, 0, 2))
        self._readonly_view = pmui.Column(self._summary(), self._notice, sizing_mode="stretch_width", margin=0)
        self._redacted_notice = _plain_typography("", variant="body2", margin=0)
        self._watcher = self.request.param.watch(self._render, ["status", "answerable"])
        self._update_controls()
        self._render()

    def __panel__(self):
        return self._layout

    @property
    def current_user(self) -> str | None:
        return self.user or _current_user()

    @property
    def permitted(self) -> bool:
        """Whether the current user may answer, by this card's ``can_answer`` and the runner's."""
        request, user = self.request, self.current_user
        if self.state is not None and self.state.requester_refusal(request, user):
            return False
        check = getattr(self.state, "_answer_check", None)
        if check is not None and check(request, user):
            return False
        if self.can_answer is None:
            return True
        try:
            return bool(self.can_answer(request, user))
        except Exception:
            return False

    @property
    def answers(self) -> list[dict[str, Any] | None]:
        """The answer given so far to each question, None where none is."""
        return [f.answer for f in self._fields]

    def pick(self, header: str, *labels: str):
        """Pick the options ``labels`` of the question ``header``, as a person would."""
        field = self._field(header)
        multi = field.question.get("multi_select")
        field.choices.value = list(labels) if multi else (labels[0] if labels else None)

    def type_answer(self, header: str, text: str):
        """Type ``text`` as the answer to the question ``header``, as a person would."""
        self._field(header)._set_text(text)

    def _field(self, header: str) -> _Field:
        return next(f for f in self._fields if f.header == header)

    @property
    def current_field(self) -> _Field:
        return self._fields[min(self.question_index, len(self._fields) - 1)] if self._stepped() else self._fields[0]

    def type_current(self, text: str):
        """Take ``text`` as the typed answer of the question shown, see ``composer_text``."""
        if self._fields:
            self.current_field.set_typed(text)

    def pick_index(self, number: int) -> bool:
        """Pick (or for several-choice questions toggle) option ``number``, counting from 1, of the question shown."""
        if not self._fields:
            return False
        field = self.current_field
        if field.choices is None or not 1 <= number <= len(field.options):
            return False
        label = field.options[number - 1]
        if field.question.get("multi_select"):
            value = list(field.choices.value or [])
            field.choices.value = [v for v in value if v != label] if label in value else [*value, label]
        else:
            field.choices.value = label
        return True

    def advance(self) -> bool:
        """What Enter does: show the next question once the one shown is answered, or send on the last."""
        if self._stepped() and self.question_index < len(self._fields) - 1:
            if self.current_field.answer is None:
                return False
            self.step(1)
            return True
        return self.submit()

    def _on_field_change(self, field: _Field, picked: bool):
        self._update_controls()
        if picked and self.on_typed is not None and field is self.current_field:
            self.on_typed(field.typed)
        # A single-choice pick answers the question, so the next one follows.
        if (picked and self._stepped() and field is self.current_field and not field.question.get("multi_select")
                and self.question_index < len(self._fields) - 1):
            self.step(1)

    def _update_controls(self):
        answers = self.answers
        self._send.disabled = any(a is None for a in answers)
        if self._stepped():
            index = min(self.question_index, len(answers) - 1)
            last = index == len(answers) - 1
            self._next.param.update(visible=not last, disabled=answers[index] is None)
            self._back.visible = index > 0
            self._send.visible = last
            self._step_count.param.update(object=f"{index + 1} of {len(answers)}", visible=True)
            for i, view in enumerate(self._views):
                view.visible = i == index
        else:
            self._next.visible = self._back.visible = self._step_count.visible = False

    def _stepped(self) -> bool:
        return self.one_at_a_time and len(self._fields) > 1

    def step(self, delta: int):
        """Show the next (1) or previous (-1) question when they are asked one at a time."""
        if self._stepped():
            self.question_index = max(0, min(len(self._fields) - 1, self.question_index + delta))

    @param.depends("question_index", watch=True)
    def _on_question_index(self):
        self._update_controls()
        if self.on_typed is not None:
            self.on_typed(self.current_field.typed)

    def _shown(self) -> bool:
        if self._active is None or self._active():
            return True
        self.error = "These questions are no longer shown here."
        return False

    def submit(self) -> bool:
        """Send the answers to the agent. Returns whether they were accepted."""
        if not self._shown():
            return False
        answers = self.answers
        if any(a is None for a in answers):
            self.error = "Answer every question first, or skip."
            return False
        if not self.permitted:
            self.error = self._refusal_text()
            return False
        try:
            self.state.answer_question(self.request.tool_call_id, answers, user=self.current_user)
        except (PermissionError, ValueError) as e:
            self.error = str(e)
            return False
        self.error = ""
        return True

    def cancel(self) -> bool:
        """Decline to answer; the agent is told the person skipped the questions."""
        if not self._shown():
            return False
        if not self.permitted:
            self.error = self._refusal_text()
            return False
        try:
            self.state.cancel_question(self.request.tool_call_id, user=self.current_user)
        except (PermissionError, ValueError) as e:
            self.error = str(e)
            return False
        self.error = ""
        return True

    def _refusal_text(self) -> str:
        refusal = self.state.requester_refusal(self.request, self.current_user) if self.state is not None else None
        return refusal or self.policy_message

    @param.depends("error", watch=True)
    def _show_error(self):
        self._error.param.update(object=_escape_markdown(self.error), visible=bool(self.error))

    @param.depends("embedded", "can_answer", "user", "policy_message", watch=True)
    def _render(self, *_):
        request = self.request
        pending = request.status == "pending"
        color = "warning.main" if pending else ("success.main" if request.status == "answered" else "text.disabled")
        if self.embedded:
            sx = {"padding": "2px 0 2px 10px", "border": 0, "borderLeft": "3px solid", "borderRadius": 0, "background": "transparent"}
            self._layout.param.update(variant="elevation", elevation=0, margin=(2, 0))
        else:
            sx = {"padding": "12px 14px", "borderLeft": "4px solid", "borderRadius": "8px"}
            self._layout.param.update(variant="outlined", margin=(6, 0))
        self._layout.sx = {**sx, "borderLeftColor": color}
        if not pending:
            self._layout.objects = [self._summary()]
            return
        answerable = request.answerable and not self.readonly
        permitted = answerable and self.permitted
        if not request.answerable:
            text = "Waiting for the run's answerer."
        elif answerable and not permitted:
            text = self._refusal_text()
        else:
            text = "Waiting for an answer."
        if self.redacted:
            self._redacted_notice.object = _escape_markdown(text)
            objects = [self._redacted_notice]
        else:
            if permitted and self._form is None:
                numbered = len(self._fields) > 1
                actions = pn.ui.Row(
                    self._step_count, pn.ui.Spacer(sizing_mode="stretch_width"), self._skip, self._back, self._next, self._send,
                    sizing_mode="stretch_width", margin=0, align="center",
                )
                self._views = [f.view(numbered, self.composer_text) for f in self._fields]
                self._form = pmui.Column(
                    *([self._title] if self.show_title else []), *self._views, self._error, actions,
                    sizing_mode="stretch_width", margin=0,
                )
                self._update_controls()
            if self._form is not None:
                self._form.visible = permitted
            self._notice.object = _escape_markdown(text)
            self._readonly_view.visible = not permitted
            objects = [view for view in (self._form, self._readonly_view) if view is not None]
        if [id(o) for o in self._layout.objects] != [id(o) for o in objects]:
            self._layout.objects = objects

    def _summary(self) -> pmui.Column:
        request = self.request
        answered = request.status == "answered"
        if request.status == "pending":
            rows = [
                (q.get("question") or q.get("header") or "", ", ".join(o.get("label") or "" for o in q.get("options") or []), "qa-options")
                for q in request.questions
            ]
            return _qa_html(rows)
        if answered:
            verdict = "Answered"
        else:
            verdict = "Skipped" if request.user or request.actor is None else "Not answered"
        if request.actor == "answerer":
            who = " by the run's answerer"
        elif request.user:
            who = f" by **{_escape_markdown(request.user)}**"
        else:
            who = ""
        when = f" at {_format_time(request.resolved_at)}" if request.resolved_at else ""
        items = [pmui.Row(
            pmui.Chip(
                label=verdict, size="small", color="success" if answered else "default",
                icon="question_answer" if answered else "do_not_disturb_on", margin=(0, 8, 0, 0),
            ),
            pmui.Typography(f"{who}{when}".strip(), variant="body2", margin=0, plugins=[inert_markdown], disable_math=True),
            sizing_mode="stretch_width", margin=0, align="center", css_classes=["question-verdict"],
        )]
        if self.redacted:
            return pmui.Column(*items, sizing_mode="stretch_width", margin=0)
        items.append(_qa_html([
            (q.get("question") or q.get("header") or "", ", ".join(request.answer_for(q.get("header") or "")) if answered else "", "question-answer")
            for q in request.questions
        ]))
        if request.reason and not answered and request.actor:
            items.append(_plain_typography(request.reason, variant="caption", color="text.secondary", margin=(4, 0, 0, 2)))
        return pmui.Column(*items, sizing_mode="stretch_width", margin=0)

    def release(self):
        """Stop following the request, e.g. when the view showing the card is cleared."""
        if self._watcher is not None:
            self.request.param.unwatch(self._watcher)
            self._watcher = None


_QA_CSS = """
:host { width: 100%; }
.qa { display: flex; flex-direction: column; gap: 6px; margin: 6px 2px 0 2px; font-size: 0.875rem; line-height: 1.45;
      font-family: var(--mui-font-family, inherit); }
.qa-q { color: var(--mui-palette-text-secondary, #6b6b6b); white-space: pre-wrap; overflow-wrap: anywhere; }
.question-answer { color: var(--mui-palette-text-primary, inherit); font-weight: 500; white-space: pre-wrap; overflow-wrap: anywhere; }
.qa-options { color: var(--mui-palette-text-primary, inherit); }
"""


def _qa_html(rows: list[tuple[str, str, str]]) -> pn.pane.HTML:
    # Questions, options and typed answers are escaped: they are model output or user input.
    body = "".join(
        f'<div><div class="qa-q">{html.escape(q)}</div>' + (f'<div class="{cls}">{html.escape(a)}</div>' if a else "") + "</div>"
        for q, a, cls in rows
    )
    return pn.pane.HTML(f'<div class="qa">{body}</div>', stylesheets=[_QA_CSS], sizing_mode="stretch_width", margin=0)


def question_factory(request: QuestionRequest, state: RunState, **params) -> QuestionCard:
    """Build a QuestionCard, matching the ``Callable[[QuestionRequest, RunState], Viewable]`` hook."""
    return QuestionCard(request=request, state=state, **params)


__all__ = ["QuestionCard", "question_factory"]
