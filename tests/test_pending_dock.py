import panel as pn
import param
import pytest
from panel.util import edit_readonly

from panel_agents import AgentChat, RunState
from panel_agents import events as ev
from panel_agents.components.approval import ApprovalAction, ApprovalCard
from panel_agents.components.chat import _REASON_PLACEHOLDER
from panel_agents.components.pending_dock import PendingDock, decision_record
from panel_agents.components.question import QuestionCard

QUESTIONS = [{"header": "Years", "question": "Which years?", "options": [{"label": "2022-2025"}, {"label": "2022-2026"}]}]


def make_state():
    state = RunState(flush_interval=0)
    state.apply(ev.RunStarted(run_id="r"))
    return state


def ask_approval(state, tool_call_id="t1", tool_name="post", timestamp=1.0, **params):
    state.apply(ev.ToolCallStart(tool_call_id=tool_call_id, tool_name=tool_name, run_id="r"))
    state.apply(ev.ApprovalRequested(
        tool_call_id=tool_call_id, tool_name=tool_name, args={"channel": "#ops"}, run_id="r", timestamp=timestamp, **params,
    ))


def ask_question(state, tool_call_id="q1", timestamp=2.0):
    state.apply(ev.ToolCallStart(tool_call_id=tool_call_id, tool_name="ask_user_question", run_id="r"))
    state.apply(ev.QuestionAsked(tool_call_id=tool_call_id, tool_name="ask_user_question", questions=QUESTIONS, run_id="r", timestamp=timestamp))


def type_text(widget, text):
    with edit_readonly(widget):
        widget.value_input = text


def press(dock, token=None, **data):
    """A key message from the browser, typed at the item shown unless ``token`` names another."""
    dock._on_key(type("Msg", (), {"data": {**data, "token": dock._keys.token if token is None else token}})())


def test_dock_shows_the_oldest_item_first_and_steps_through_the_rest():
    state = make_state()
    dock = PendingDock(state)
    assert not dock.__panel__().visible

    ask_approval(state, timestamp=1.0)
    ask_question(state, timestamp=2.0)

    assert [r.tool_call_id for r in dock.pending] == ["t1", "q1"]
    assert isinstance(dock.card, ApprovalCard) and dock.__panel__().visible
    assert dock._counter.object == "1 of 2" and dock._stepper.visible
    dock.step(1)
    assert isinstance(dock.card, QuestionCard) and dock._counter.object == "2 of 2"
    dock.step(1)
    assert dock.current is state.approvals["t1"]


def test_dock_keeps_its_place_while_items_arrive_and_shows_the_oldest_after_a_decision():
    state = make_state()
    dock = PendingDock(state)
    ask_approval(state, "t1", timestamp=1.0)
    ask_approval(state, "t2", timestamp=2.0)
    dock.step(1)
    ask_approval(state, "t3", timestamp=3.0)
    assert dock.current is state.approvals["t2"]

    assert dock.approve()
    assert dock.current is state.approvals["t1"] and len(dock.pending) == 2
    assert dock.deny() and dock.approve()
    assert dock.current is None and not dock.__panel__().visible


def test_dock_sends_the_typed_reason_and_clears_it():
    state = make_state()
    chat = AgentChat(state)
    ask_approval(state)
    box = chat.feed._widget
    type_text(box, "  ops asked for it ")

    assert chat.pending_dock.deny()

    request = state.approvals["t1"]
    assert (request.status, request.reason) == ("denied", "ops asked for it")
    assert box.value_input == ""


def test_input_is_the_reason_while_an_approval_waits():
    state = make_state()
    chat = AgentChat(state, placeholder="Ask away", queue_while_running=True)
    box = chat.feed._widget
    assert (box.placeholder, box.disabled_enter) == ("Ask away", False)

    ask_approval(state)
    assert box.placeholder.startswith("Reason") and box.disabled_enter
    assert "agent-chat-noticed" in box.css_classes

    chat.pending_dock.approve()
    assert box.placeholder == "Ask away"
    assert "agent-chat-noticed" not in box.css_classes


@pytest.mark.parametrize("item", ["approval", "question"])
def test_refused_users_see_the_item_read_only(item):
    state = make_state()
    (ask_approval if item == "approval" else ask_question)(state)
    refuse = lambda request, user: user == "alice"  # noqa: E731
    bob = PendingDock(state, user="bob", can_approve=refuse, can_answer=refuse)
    alice = PendingDock(state, user="alice", can_approve=refuse, can_answer=refuse)

    assert not bob.permitted and alice.permitted
    assert not bob._footer.visible
    assert alice._footer.visible is (item == "approval")
    if item == "approval":
        assert not bob.approve() and state.approvals["t1"].status == "pending"
    else:
        assert not bob.card.cancel() and state.questions["q1"].status == "pending"
    bob.can_approve = bob.can_answer = None
    assert bob.permitted


def test_dock_answers_questions_through_its_card():
    state = make_state()
    dock = PendingDock(state)
    ask_question(state)
    dock.card.pick("Years", "2022-2025")
    assert dock.card.submit()
    assert dock.current is None
    record = decision_record(state.questions["q1"])
    assert (record.verdict, record.detail) == ("Asked", "Years → 2022-2025")


@pytest.mark.parametrize(("decision", "expected"), [
    ({"approved": True, "user": "alice"}, ("Approved", "success", "", "alice")),
    ({"approved": False, "user": "alice", "reason": "on leave"}, ("Denied", "error", "“on leave”", "alice")),
    ({"approved": False, "actor": "run", "reason": "cancelled"}, ("Not decided", "neutral", "the run stopped", "")),
    ({"approved": False, "actor": "timeout", "reason": "late"}, ("Not decided", "neutral", "nobody decided in time", "")),
    ({"approved": True, "actor": "ApprovalReviewer"}, ("Approved", "success", "", "ApprovalReviewer")),
])
def test_decision_record_reads_what_happened(decision, expected):
    state = make_state()
    ask_approval(state)
    state.apply(ev.ApprovalResolved(tool_call_id="t1", run_id="r", timestamp=0, **decision))
    record = decision_record(state.approvals["t1"])
    assert (record.verdict, record.tone, record.detail, record.who) == expected


def test_timeline_keeps_one_line_per_docked_call():
    state = make_state()
    chat = AgentChat(state)
    ask_approval(state)
    card = chat.view_for(state.tool_calls["t1"])

    assert card.collapsed and not card._approval.visible
    assert "Waits for your OK" in card._header.object and "below" in card._header.object
    type_text(chat.feed._widget, "too noisy")
    chat.pending_dock.deny()
    assert "Denied" in card._header.object and "too noisy" in card._header.object
    assert not chat._foldable(state.tool_calls["t1"])

    replayed = AgentChat(RunState.from_events(state.events), readonly=True)
    assert not replayed.view_for(replayed.state.tool_calls["t1"]).docked


def test_a_question_answered_by_the_run_is_not_read_as_undecided():
    state = make_state()
    ask_question(state)
    state.apply(ev.QuestionAnswered(
        tool_call_id="q1", answers=[{"header": "Years", "selected": ["2022-2026"]}], actor="run", run_id="r", timestamp=0,
    ))
    record = decision_record(state.questions["q1"])
    assert record.verdict == "Asked" and "2022-2026" in record.detail
    replayed = RunState.from_events(state.events)
    assert decision_record(replayed.questions["q1"]) == record


@pytest.mark.parametrize("external", [False, True])
def test_deciding_the_last_of_two_in_a_chat_moves_back_to_the_first(external):
    state = make_state()
    chat = AgentChat(state)
    ask_approval(state, "t1", timestamp=1.0)
    ask_approval(state, "t2", timestamp=2.0)
    dock = chat.pending_dock
    dock.step(1)
    assert dock.current is state.approvals["t2"]

    if external:
        state.resolve_approval("t2", True)
    else:
        assert dock.approve()

    assert state.approvals["t2"].status == "approved"
    assert dock.current is state.approvals["t1"] and dock.index == 0
    assert dock.deciding == "t1"


def test_a_late_click_cannot_decide_the_next_request():
    state = make_state()
    dock = PendingDock(state)
    ask_approval(state, "t1", timestamp=1.0)
    ask_approval(state, "t2", timestamp=2.0)
    deny_a, approve_a = dock._actions["t1"][1]
    assert dock.approve()
    assert dock.current is state.approvals["t2"]

    approve_a.clicks += 1
    deny_a.clicks += 1
    assert not dock._decide(state.approvals["t1"], True)
    assert state.approvals["t2"].status == "pending"
    assert "no longer shown" in dock._error.object


def test_markup_in_errors_shows_literally():
    state = make_state()
    ask_approval(state)
    dock = PendingDock(state)
    dock._show_error("[x](javascript:alert(1)) <b>")
    assert "<b>" not in dock._error.object and "](javascript" not in dock._error.object


def test_draft_and_reasons_stay_apart(monkeypatch):
    state = make_state()
    chat = AgentChat(state, queue_while_running=True)
    box = chat.feed._widget
    type_text(box, "my next question")
    ask_approval(state, "t1", timestamp=1.0)
    ask_approval(state, "t2", timestamp=2.0)
    assert box.value_input == ""
    type_text(box, "reason for one")
    chat.pending_dock.step(1)
    assert box.value_input == ""
    type_text(box, "reason for two")
    chat.pending_dock.step(1)
    assert box.value_input == "reason for one"

    assert chat.pending_dock.deny()
    assert state.approvals["t1"].reason == "reason for one"
    assert box.value_input == "reason for two"
    state.resolve_approval("t2", False)
    assert state.approvals["t2"].reason is None
    assert box.value_input == "my next question"


def test_deny_without_typing_sends_no_reason_and_keeps_the_edit():
    state = make_state()
    chat = AgentChat(state, queue_while_running=True)
    state.running = True
    import asyncio

    asyncio.run(chat.submit("queued"))
    chat.edit_queued(0)
    assert chat.feed._widget.value_input == "queued"
    ask_approval(state)
    assert chat.feed._widget.value_input == ""
    chat.edit_queued(0)
    assert not chat.notices.items[0].get("actions")
    assert chat.pending_dock.deny()
    assert state.approvals["t1"].reason is None
    assert chat.feed._widget.value_input == "queued" and chat._editing is not None


def test_revoking_permission_hands_the_input_back():
    state = make_state()
    chat = AgentChat(state)
    box = chat.feed._widget
    type_text(box, "draft")
    ask_approval(state)
    type_text(box, "why")
    chat.can_approve = lambda request, user: False
    assert chat.pending_dock.deciding is None and box.value_input == "draft"
    chat.can_approve = None
    assert box.value_input == "why"


def test_denying_pauses_the_queue():
    state = make_state()
    chat = AgentChat(state, callback=lambda text: None, queue_while_running=True)
    state.running = True
    import asyncio

    asyncio.run(chat.submit("follow-up"))
    ask_approval(state)
    chat.pending_dock.deny()
    assert chat.paused and chat.notices.items[0]["title"] == "Paused: follow-up"


def test_custom_and_none_factories_keep_the_in_card_path():
    import panel as pn

    state = make_state()
    chat = AgentChat(state, approval_factory=None, question_factory=lambda request, run_state: pn.ui.Markdown("mine"))
    assert chat.pending_dock.kinds == []
    ask_approval(state)
    ask_question(state)
    assert chat.pending_dock.current is None
    card = chat.view_for(state.tool_calls["t1"])
    assert card.docked == [] and card._approval.visible
    question = chat.view_for(state.tool_calls["q1"])
    assert question._question[0].object == "mine"

    from panel_agents.components.question import question_factory

    chat.question_factory = question_factory
    assert chat.pending_dock.kinds == ["question"] and question.docked == ["question"]
    assert chat.pending_dock.current is state.questions["q1"]


def test_questions_are_asked_one_at_a_time():
    state = make_state()
    state.apply(ev.ToolCallStart(tool_call_id="q2", tool_name="ask_user_question", run_id="r"))
    questions = [*QUESTIONS, {"header": "Region", "question": "Which region?", "options": [{"label": "EU"}, {"label": "US"}]}]
    state.apply(ev.QuestionAsked(tool_call_id="q2", tool_name="ask_user_question", questions=questions, run_id="r"))
    card = PendingDock(state).card
    assert card._views[0].visible and not card._views[1].visible
    assert card._next.visible and card._next.disabled and not card._send.visible and not card._back.visible
    assert card._step_count.object == "1 of 2"
    card.pick("Years", "2022-2025")
    # A single-choice pick answers the question, so the next one follows.
    assert card._views[1].visible and card._back.visible and card._send.visible and not card._next.visible
    assert card._step_count.object == "2 of 2"
    card.pick("Region", "EU")
    assert card.submit() and state.questions["q2"].status == "answered"


def test_the_composer_is_the_other_answer_and_enter_moves_on():
    state = make_state()
    questions = [*QUESTIONS, {"header": "Region", "question": "Which region?", "options": [{"label": "EU"}, {"label": "US"}]}]
    chat = AgentChat(state)
    box, dock = chat.feed._widget, chat.pending_dock
    type_text(box, "draft")
    state.apply(ev.QuestionAsked(tool_call_id="q2", tool_name="ask_user_question", questions=questions, run_id="r"))
    ask = dock.card
    assert dock.answering == "q2" and box.value_input == "" and ask.composer_text
    assert not any(isinstance(o, type(box)) for o in ask._views[0].objects)

    assert not dock.enter() and ask.question_index == 0
    type_text(box, "2021 only")
    assert ask.answers[0] == {"header": "Years", "custom_answer": "2021 only"}
    assert dock.enter() and ask.question_index == 1 and box.value_input == ""
    assert ask.pick_index(2) and ask.answers[1] == {"header": "Region", "selected": ["US"]}
    type_text(box, "APAC")
    assert ask.answers[1] == {"header": "Region", "custom_answer": "APAC"}
    ask.pick_index(1)
    assert box.value_input == "" and ask.answers[1] == {"header": "Region", "selected": ["EU"]}
    ask.step(-1)
    assert box.value_input == "2021 only"
    ask.step(1)
    press(dock, key="enter", text=None)
    request = state.questions["q2"]
    assert request.answer_for("Years") == ["2021 only"] and request.answer_for("Region") == ["EU"]
    assert dock.answering is None and box.value_input == "draft"


def test_no_key_decides_an_approval():
    state = make_state()
    ask_approval(state)
    dock = PendingDock(state)
    assert dock._keys.mode == ""
    for msg in ({"key": "approve"}, {"key": "pick", "number": 1}, {"key": "enter", "text": "ok"}):
        press(dock, **msg)
    assert state.approvals["t1"].status == "pending"


def test_cards_and_watchers_are_released():
    state = make_state()
    dock = PendingDock(state)
    ask_approval(state)
    card = dock.card
    assert dock._watcher is not None
    for hook in (lambda r, u: True, None, lambda r, u: True):
        dock.can_approve = hook
    assert card._watcher is None and len(dock._cards) == 1
    state.resolve_approval("t1", True)
    assert dock._watcher is None and dock._cards == {} and dock._actions == {}


def test_retired_controls_cannot_decide_a_request_reusing_the_id():
    state = make_state()
    dock = PendingDock(state)
    ask_approval(state, "t1")
    deny, approve = dock._actions["t1"][1]
    old = state.approvals["t1"]
    state.reset()
    state.apply(ev.RunStarted(run_id="r"))
    ask_approval(state, "t1")
    assert dock.current is not old and dock.current.tool_call_id == "t1"

    approve.clicks += 1
    deny.clicks += 1
    assert not dock._decide(old, True)
    assert state.approvals["t1"].status == "pending"
    assert dock._actions["t1"][1][1] is not approve


def test_a_hidden_or_retired_question_card_cannot_answer():
    state = make_state()
    dock = PendingDock(state)
    ask_question(state, "q1", timestamp=1.0)
    ask_approval(state, "t1", timestamp=2.0)
    card = dock.card
    dock.step(1)
    assert not card.cancel() and "no longer shown" in card.error
    assert state.questions["q1"].status == "pending"
    dock.step(1)
    assert dock.card is card

    state.reset()
    state.apply(ev.RunStarted(run_id="r"))
    ask_question(state, "q1")
    assert dock.card is not card and not card.cancel()
    assert state.questions["q1"].status == "pending"


def _sync_execute(monkeypatch):
    import asyncio

    import panel as pn

    monkeypatch.setattr(pn.state, "execute", lambda fn: asyncio.run(fn()))


@pytest.mark.parametrize("index", [None, 0])
def test_cancelling_queued_messages_sends_none_of_the_cancelled(monkeypatch, index):
    import asyncio

    _sync_execute(monkeypatch)
    sent = []
    state = make_state()
    chat = AgentChat(state, callback=sent.append, add_user_message=False, queue_while_running=True)
    asyncio.run(chat.submit("one"))
    asyncio.run(chat.submit("two"))
    chat.edit_queued(0)
    state.apply(ev.RunFinished(run_id="r"))
    assert sent == []

    chat.cancel_queued(index)
    assert sent == ([] if index is None else ["two"])
    assert chat.queued == [] and chat.notices.items == []


def test_dismissing_an_edited_row_during_an_approval_drops_its_text():
    import asyncio

    state = make_state()
    chat = AgentChat(state, queue_while_running=True)
    box = chat.feed._widget
    asyncio.run(chat.submit("queued"))
    chat.edit_queued(0)
    ask_approval(state)
    assert box.value_input == ""
    chat.cancel_queued(0)
    chat.pending_dock.deny()
    assert box.value_input == "" and chat.queued == []


def test_moving_the_edit_lets_the_head_go_once_idle(monkeypatch):
    import asyncio

    _sync_execute(monkeypatch)
    sent = []
    state = make_state()
    chat = AgentChat(state, callback=sent.append, add_user_message=False, queue_while_running=True)
    asyncio.run(chat.submit("one"))
    asyncio.run(chat.submit("two"))
    chat.edit_queued(0)
    state.apply(ev.RunFinished(run_id="r"))
    assert sent == []
    chat.edit_queued(1)
    assert sent == ["one"] and chat.queued == ["two"]


@pytest.mark.parametrize("dock_pending", [True, False])
def test_only_an_accepted_denial_pauses_the_queue(monkeypatch, dock_pending):
    import asyncio

    _sync_execute(monkeypatch)
    sent = []
    state = make_state()
    chat = AgentChat(state, callback=sent.append, add_user_message=False, queue_while_running=True, dock_pending=dock_pending)
    asyncio.run(chat.submit("follow-up"))
    ask_approval(state)
    state.resolve_approval("t1", False, user="alice")
    assert chat.paused
    chat.resume_queued()
    state.apply(ev.ApprovalResolved(tool_call_id="t1", approved=False, user="alice", run_id="r"))
    assert not chat.paused
    state.apply(ev.RunFinished(run_id="r"))
    assert sent == ["follow-up"]


def test_a_denial_holds_the_queue_past_the_end_of_the_run(monkeypatch):
    import asyncio

    _sync_execute(monkeypatch)
    sent = []
    state = make_state()
    chat = AgentChat(state, callback=sent.append, add_user_message=False, queue_while_running=True, dock_pending=False)
    asyncio.run(chat.submit("follow-up"))
    ask_approval(state)
    state.resolve_approval("t1", False)
    state.apply(ev.RunFinished(run_id="r"))
    assert sent == [] and chat.paused and chat.queued == ["follow-up"]


def test_a_question_step_gets_its_own_key_token():
    state = make_state()
    two = [
        {"header": "Years", "question": "Which years?", "options": [{"label": "2022"}, {"label": "2023"}]},
        {"header": "Region", "question": "Which region?", "options": [{"label": "EU"}, {"label": "US"}]},
    ]
    state.apply(ev.QuestionAsked(tool_call_id="q", tool_name="ask_user_question", questions=two, run_id="r"))
    dock = PendingDock(state, reason_input=AgentChat(state=state, dock_pending=False).feed._widget)
    first = dock._keys.token
    press(dock, key="pick", number=1)
    assert dock.card.question_index == 1 and dock._keys.token != first
    press(dock, token=first, key="pick", number=2)
    assert dock.card.answers[1] is None


@pytest.mark.parametrize(("options", "expected"), [([], 0), ([{"label": "a"}, {"label": "b"}], 2)])
def test_digits_are_shortcuts_only_for_the_options_shown(options, expected):
    state = make_state()
    questions = [{"header": "Year", "question": "What year?", "options": options}]
    state.apply(ev.QuestionAsked(tool_call_id="q", tool_name="ask_user_question", questions=questions, run_id="r"))
    chat = AgentChat(state=state)
    assert chat.pending_dock._keys.options == expected


def test_a_permission_refresh_keeps_the_typed_answer_and_its_form_in_step():
    state = make_state()
    questions = [{"header": "Year", "question": "What year?", "options": []}]
    state.apply(ev.QuestionAsked(tool_call_id="q", tool_name="ask_user_question", questions=questions, run_id="r"))
    chat = AgentChat(state=state)
    box = chat.feed._widget
    type_text(box, "2026")
    assert chat.pending_dock.card.answers == [{"header": "Year", "custom_answer": "2026"}]

    chat.can_answer = lambda request, user: True

    assert box.value_input == "2026"
    assert chat.pending_dock.card.answers == [{"header": "Year", "custom_answer": "2026"}]
    assert not chat.pending_dock.card._send.disabled

    chat.can_answer = lambda request, user: False
    assert chat.pending_dock.answering is None
    chat.can_answer = None
    assert box.value_input == "" and chat.pending_dock.card.answers == [None]


class AskerCard(ApprovalCard):
    """An app's approval card: a preview of its own, a Change action and only the person who asked decides."""

    asked_by = param.String(default=None, allow_None=True)

    read_only = param.Boolean(default=False)

    def __init__(self, request=None, state=None, changed=None, **params):
        super().__init__(request=request, state=state, can_approve=self._mine, **params)
        self.preview = pn.ui.Typography(f"Posts to {self.request.args['channel']}", css_classes=["asker-preview"])
        self.extra_actions = [ApprovalAction("Change", on_decided=changed)]

    def _mine(self, request, user):
        return not self.read_only and user == self.asked_by


def asker_factory(changed=None, **params):
    return lambda request, state: AskerCard(request, state, changed=changed, asked_by="alice", **params)


def test_a_custom_card_docks_with_its_preview_and_actions():
    state = make_state()
    changed = []
    chat = AgentChat(state, approval_factory=asker_factory(changed.append))
    dock = chat.pending_dock
    assert dock.kinds == ["approval", "question"]
    ask_approval(state)

    card = dock.card
    assert isinstance(card, AskerCard) and card.embedded and not card.show_actions
    assert dock._body.objects[0] in (card, card.__panel__()) and card.preview in card._pending_view.objects
    assert "approval" in chat.view_for(state.tool_calls["t1"]).docked
    assert not dock.permitted and not dock._footer.visible
    dock.user = "alice"
    card = dock.card
    assert dock.permitted and dock.deciding == "t1" and dock._footer.visible
    change, deny, approve = dock._buttons.objects
    assert change.label == "Change" and (deny.label, approve.label) == ("Deny", "Approve")

    type_text(chat.feed._widget, "wrong channel")
    change.clicks += 1
    request = state.approvals["t1"]
    assert (request.status, request.reason, request.user) == ("denied", "wrong channel", "alice")
    assert changed == [request] and chat.feed._widget.value_input == ""


def test_the_composer_reason_reaches_a_custom_cards_approval():
    state = make_state()
    chat = AgentChat(state, approval_factory=asker_factory())
    chat.pending_dock.user = "alice"
    ask_approval(state)
    type_text(chat.feed._widget, "fine by me")
    assert chat.pending_dock.approve()
    assert (state.approvals["t1"].status, state.approvals["t1"].reason) == ("approved", "fine by me")


@pytest.mark.parametrize("who", ["bob", "read_only", "dock_refuses"])
def test_refused_users_see_a_custom_card_read_only(who):
    state = make_state()
    changed = []
    params = {"read_only": True} if who == "read_only" else {}
    dock = PendingDock(
        state, approval_factory=asker_factory(changed.append, **params), user="bob" if who == "bob" else "alice",
        can_approve=(lambda request, user: False) if who == "dock_refuses" else None,
    )
    ask_approval(state)

    assert isinstance(dock.card, AskerCard) and not dock.permitted
    assert not dock._footer.visible and dock.deciding is None
    assert not dock.approve() and not dock.deny()
    change = dock._extras_for(dock.current, dock.card)[0]
    change.clicks += 1
    assert not dock.card.act(dock.card.extra_actions[0])
    assert state.approvals["t1"].status == "pending" and changed == []


def test_the_dock_hook_holds_even_when_a_card_overrides_permitted():
    class Lenient(ApprovalCard):
        @property
        def permitted(self):
            return True

    state = make_state()
    dock = PendingDock(state, approval_factory=lambda r, s: Lenient(r, s), can_approve=lambda request, user: False)
    ask_approval(state)
    assert isinstance(dock.card, Lenient) and not dock.permitted and not dock._footer.visible
    assert not dock.approve() and state.approvals["t1"].status == "pending"


def test_a_card_overriding_permitted_cannot_skip_its_own_hook():
    class Lenient(ApprovalCard):
        @property
        def permitted(self):
            return True

    state = make_state()
    dock = PendingDock(state, approval_factory=lambda r, s: Lenient(r, s, can_approve=lambda request, user: False))
    ask_approval(state)
    assert not dock.permitted and not dock._footer.visible
    assert not dock.approve() and state.approvals["t1"].status == "pending"


def wrapped(r, s):
    return pn.ui.Column(ApprovalCard(r, s))


@pytest.mark.parametrize("factory", ["markdown", "wrapped", "other_call", "same_id_other_state", "own_user", "own_identity"])
def test_a_view_the_dock_cannot_decide_through_is_never_mounted(factory):
    class Admin(ApprovalCard):
        @property
        def current_user(self):
            return "admin"

    state, other = make_state(), make_state()
    ask_approval(other, "elsewhere")
    ask_approval(other, "t1")
    built, decided = [], []
    factories = {
        "markdown": lambda r, s: pn.ui.Markdown("mine"),
        "wrapped": wrapped,
        "other_call": lambda r, s: ApprovalCard(other.approvals["elsewhere"], other),
        "same_id_other_state": lambda r, s: ApprovalCard(other.approvals[r.tool_call_id], other),
        "own_user": lambda r, s: ApprovalCard(r, s, user="admin"),
        "own_identity": lambda r, s: Admin(r, s),
    }

    def factory_fn(r, s):
        view = factories[factory](r, s)
        if isinstance(view, ApprovalCard):
            view.extra_actions = [ApprovalAction("Change", on_decided=decided.append)]
        built.append(view)
        return view

    dock = PendingDock(state, approval_factory=factory_fn, user="bob")
    ask_approval(state)
    assert dock.current is state.approvals["t1"] and built
    assert dock._body.objects == [dock._inert] and dock._buttons.objects == []
    assert not dock.permitted and not dock._footer.visible and dock.deciding is None
    assert not dock.approve() and not dock.deny()
    assert all(r.status == "pending" for r in [*state.approvals.values(), *other.approvals.values()]) and decided == []


def test_a_docked_card_decides_as_the_dock_user_even_if_the_app_changes_it():
    state = make_state()
    changed = []
    dock = PendingDock(state, approval_factory=asker_factory(changed.append), user="alice")
    ask_approval(state)
    card = dock.card
    assert card.user == "alice" and dock.permitted
    card.user = "admin"
    assert not dock.permitted and not dock._footer.visible and dock.deciding is None
    assert dock._body.objects == [dock._inert]
    assert not dock.approve() and state.approvals["t1"].status == "pending"
    card.user = "alice"
    card.show_actions = True
    assert not dock.permitted and dock._body.objects == [dock._inert]
    card.show_actions = False
    assert dock.permitted and dock._body.objects[0] in (card, card.__panel__()) and dock._footer.visible
    dock.reason_input = pn.ui.TextInput()
    type_text(dock.reason_input, "nope")
    dock._buttons.objects[0].clicks += 1
    request = state.approvals["t1"]
    assert (request.status, request.user, request.reason) == ("denied", "alice", "nope") and changed == [request]


def test_the_dock_follows_the_cards_permission_and_batched_changes():
    state = make_state()
    dock = PendingDock(state, approval_factory=lambda r, s: ApprovalCard(r, s))
    ask_approval(state)
    card = dock.card
    assert dock.permitted and dock._footer.visible and dock.deciding == "t1"
    card.can_approve = lambda request, user: False
    assert not dock.permitted and not dock._footer.visible and dock.deciding is None
    card.can_approve = lambda request, user: True
    assert dock.permitted and dock._footer.visible and dock.deciding == "t1"
    card.param.update(editing=True, extra_actions=[ApprovalAction("New")])
    assert [b.label for b in dock._buttons.objects] == ["New", "Deny", "Approve"]
    assert card._extras.objects == []


def test_no_key_decides_a_custom_approval():
    state = make_state()
    dock = PendingDock(state, approval_factory=asker_factory(), user="alice")
    ask_approval(state)
    assert dock.permitted and dock._keys.mode == ""
    for msg in ({"key": "approve"}, {"key": "pick", "number": 1}, {"key": "enter", "text": "ok"}):
        press(dock, **msg)
    assert state.approvals["t1"].status == "pending"


def test_changing_the_factory_rebuilds_the_docked_card():
    state = make_state()
    chat = AgentChat(state)
    ask_approval(state)
    assert type(chat.pending_dock.card) is ApprovalCard
    chat.approval_factory = asker_factory()
    assert isinstance(chat.pending_dock.card, AskerCard)
    chat.approval_factory = None
    assert chat.pending_dock.kinds == ["question"] and chat.pending_dock.current is None


def admin_only(state):
    state._decision_check = lambda request, user, args, approved: None if user == "admin" else "Only admin may decide."


def ops_only(request, user):
    return request.args.get("channel") == "#ops"


def edit_channel(card, channel):
    card.editing = True
    card.form.field("channel").value = channel


@pytest.mark.parametrize("decide", ["approve", "action"])
def test_replacing_the_cards_hook_keeps_the_chats_check_on_edited_arguments(decide):
    state = make_state()
    changed = []
    chat = AgentChat(
        state, can_approve=ops_only,
        approval_factory=lambda r, s: ApprovalCard(r, s, extra_actions=[ApprovalAction("Post", approve=True, on_decided=changed.append)]),
    )
    dock = chat.pending_dock
    ask_approval(state)
    card = dock.card
    card.can_approve = lambda request, user: True
    edit_channel(card, "#data")
    assert dock.permitted
    if decide == "approve":
        assert not dock.approve()
    else:
        dock._buttons.objects[0].clicks += 1
    assert state.approvals["t1"].status == "pending" and changed == []
    assert "not permitted" in card.error

    edit_channel(card, "#ops")
    assert dock.approve() and state.approvals["t1"].final_args == {"channel": "#ops"}


def test_the_cards_live_hook_checks_edited_arguments_too():
    state = make_state()
    dock = PendingDock(state, approval_factory=lambda r, s: ApprovalCard(r, s))
    ask_approval(state)
    card = dock.card
    card.can_approve = ops_only
    edit_channel(card, "#data")
    assert not dock.approve() and state.approvals["t1"].status == "pending"


@pytest.mark.parametrize("allowed", [False, True])
def test_a_card_overriding_permitted_can_narrow_but_not_widen(allowed):
    class Narrow(ApprovalCard):
        @property
        def permitted(self):
            return allowed and super().permitted

    state = make_state()
    chat = AgentChat(state, approval_factory=lambda r, s: Narrow(r, s))
    dock = chat.pending_dock
    ask_approval(state)
    assert dock.permitted is allowed and dock._footer.visible is allowed
    assert dock.deciding == ("t1" if allowed else None)
    assert (chat.feed._widget.placeholder == _REASON_PLACEHOLDER) is allowed
    assert dock.approve() is allowed
    assert state.approvals["t1"].status == ("approved" if allowed else "pending")


def alice_only(request, user):
    return user == "alice"


@pytest.mark.parametrize("override", ["permitted", "_allows"])
@pytest.mark.parametrize("decision", ["approve", "deny", "change"])
def test_a_card_override_cannot_widen_who_decides(override, decision):
    class Lenient(ApprovalCard):
        pass

    setattr(Lenient, override, property(lambda self: True) if override == "permitted" else (lambda self, args: True))
    state = make_state()
    changed = []
    dock = PendingDock(state, user="bob", approval_factory=lambda r, s: Lenient(
        r, s, can_approve=alice_only, extra_actions=[ApprovalAction("Change", on_decided=changed.append)],
    ))
    ask_approval(state)
    card = dock.card
    assert isinstance(card, Lenient) and not dock.permitted and not dock._footer.visible
    assert card._edit_toggle.disabled and card._policy.visible
    if decision == "change":
        dock._extras_for(dock.current, card)[0].clicks += 1
    else:
        getattr(dock, decision)()
    assert not card.approve() and not card.deny()
    request = state.approvals["t1"]
    assert (request.status, request.user) == ("pending", None) and changed == []


SCHEMA = {"type": "object", "properties": {"channel": {"type": "string", "minLength": 2}}, "required": ["channel"]}


def mid_decision_chat(**card_params):
    """A chat whose card hook runs ``trigger[0]`` once while a click is being decided."""
    state, other = make_state(), make_state()
    ask_approval(other)
    changed, trigger = [], []

    def hook(request, user):
        if trigger:
            trigger.pop()()
        return True

    chat = AgentChat(state, approval_factory=lambda r, s: ApprovalCard(
        r, s, can_approve=hook, extra_actions=[ApprovalAction("Change", on_decided=changed.append)], **card_params,
    ))
    ask_approval(state, "t1", timestamp=1.0, schema=SCHEMA)
    ask_approval(state, "t2", timestamp=2.0)
    return state, other, chat, changed, trigger


MUTATIONS = {
    "card_user": lambda chat, card, other: setattr(card, "user", "mallory"),
    "card_request": lambda chat, card, other: card.param.update(request=other.approvals["t1"], state=other),
    "chat_hook": lambda chat, card, other: setattr(chat, "can_approve", lambda request, user: False),
    "card_hook": lambda chat, card, other: setattr(card, "can_approve", lambda request, user: True),
    "step": lambda chat, card, other: chat.pending_dock.step(1),
    "action": lambda chat, card, other: setattr(card, "extra_actions", []),
    "form": lambda chat, card, other: setattr(card.form.field("channel"), "value", "x"),
    "reason_input": lambda chat, card, other: setattr(chat.pending_dock, "reason_input", None),
    "reason": lambda chat, card, other: type_text(chat.feed._widget, "something else"),
}


@pytest.mark.parametrize(("mutation", "decision"), [
    (m, d) for m in MUTATIONS for d in ("approve", "action") if (m, d) != ("action", "approve")
])
def test_a_change_made_while_a_click_is_checked_decides_nothing(mutation, decision):
    state, other, chat, changed, trigger = mid_decision_chat()
    dock, box = chat.pending_dock, chat.feed._widget
    card = dock.card
    edit_channel(card, "#data")
    type_text(box, "go ahead")
    trigger.append(lambda: MUTATIONS[mutation](chat, card, other))
    if decision == "approve":
        assert not dock.approve()
    else:
        dock._extras_for(dock.current, card)[0].clicks += 1
    assert not trigger
    for request in (state.approvals["t1"], other.approvals["t1"]):
        assert (request.status, request.user, request.reason) == ("pending", None, None)
    assert changed == []


def test_an_edit_made_invalid_while_a_click_is_checked_is_not_approved():
    state, other, chat, changed, trigger = mid_decision_chat()
    dock = chat.pending_dock
    card = dock.card
    edit_channel(card, "#data")
    trigger.append(lambda: setattr(card.form.field("channel"), "value", "x"))
    assert not dock.approve()
    assert state.approvals["t1"].status == "pending"
    assert not dock.approve() and "Fix the highlighted" in card.error


def test_a_click_that_decides_nothing_leaves_the_box_with_its_request():
    state, other, chat, changed, trigger = mid_decision_chat()
    dock, box = chat.pending_dock, chat.feed._widget
    type_text(box, "t1's reason")
    trigger.append(lambda: dock.step(1))
    assert not dock.approve()
    assert dock.deciding == "t2" and box.value_input == ""
    dock.step(-1)
    assert dock.deciding == "t1" and box.value_input == "t1's reason"
    assert dock.approve() and state.approvals["t1"].reason == "t1's reason"


def test_a_click_that_decides_nothing_keeps_its_reason_out_of_the_draft():
    state, other, chat, changed, trigger = mid_decision_chat()
    dock, box = chat.pending_dock, chat.feed._widget
    state.resolve_approval("t2", True)
    chat.can_approve = lambda request, user: False
    type_text(box, "my draft")
    chat.can_approve = None
    assert dock.deciding == "t1" and box.value_input == ""
    type_text(box, "the reason")
    trigger.append(lambda: setattr(chat, "can_approve", lambda request, user: False))
    assert not dock.approve()
    assert dock.deciding is None and box.value_input == "my draft"
    chat.can_approve = None
    assert dock.deciding == "t1" and box.value_input == "the reason"
    assert dock.approve() and state.approvals["t1"].reason == "the reason"
    assert box.value_input == "my draft"


@pytest.mark.parametrize("after", ["revoke", "step"])
def test_watchers_on_the_cleanup_after_a_decision_keep_the_draft_and_other_reasons(after):
    state, other, chat, changed, trigger = mid_decision_chat(require_reason="always")
    dock, box = chat.pending_dock, chat.feed._widget
    state.resolve_approval("t2", True)
    chat.can_approve = lambda request, user: False
    type_text(box, "my precious draft")
    chat.can_approve = None
    ask_approval(state, "t3", timestamp=3.0)
    dock.step(1)
    type_text(box, "t3's reason")
    dock.step(-1)
    card = dock.card
    assert not dock.approve() and card.error

    def on_clear(event):
        if not event.new:
            if after == "revoke":
                chat.can_approve = lambda request, user: False
            else:
                dock.step(1)
    card.param.watch(on_clear, "error")
    type_text(box, "go ahead")
    assert dock.approve()
    assert (state.approvals["t1"].status, state.approvals["t1"].reason) == ("approved", "go ahead")
    if after == "revoke":
        assert dock.deciding is None and box.value_input == "my precious draft"
    else:
        assert dock.deciding == "t3" and box.value_input == "t3's reason"
        assert dock.approve() and state.approvals["t3"].reason == "t3's reason"
        assert box.value_input == "my precious draft"


def test_a_standalone_box_is_cleared_after_a_decision():
    state = make_state()
    box = pn.ui.TextInput()
    dock = PendingDock(state, reason_input=box)
    ask_approval(state, "t1", timestamp=1.0)
    ask_approval(state, "t2", timestamp=2.0)
    type_text(box, "why")
    assert dock.approve() and state.approvals["t1"].reason == "why"
    assert dock.deciding == "t2" and box.value_input == ""


def test_replacing_the_cards_hook_keeps_the_chats_refusal_on_the_card():
    state = make_state()
    chat = AgentChat(state, can_approve=lambda request, user: False, approval_factory=lambda r, s: ApprovalCard(r, s))
    dock = chat.pending_dock
    ask_approval(state)
    card = dock.card
    card.can_approve = lambda request, user: True
    assert not dock.permitted and not dock._footer.visible
    assert card._edit_toggle.disabled and card._policy.visible and "not permitted" in card._policy.object
    assert not card.approve() and state.approvals["t1"].status == "pending"


def test_revoking_while_editing_closes_the_editor():
    state = make_state()
    dock = PendingDock(state, approval_factory=lambda r, s: ApprovalCard(r, s))
    ask_approval(state)
    card = dock.card
    edit_channel(card, "#data")
    assert card.editing and not card._edit_toggle.disabled
    card.can_approve = lambda request, user: False
    assert not card.editing and card._edit_toggle.disabled and not dock._footer.visible


def test_a_card_built_editing_stays_open_for_a_permitted_user():
    state = make_state()
    dock = PendingDock(state, user="alice", approval_factory=lambda r, s: ApprovalCard(r, s, editing=True))
    ask_approval(state, schema=SCHEMA)
    assert dock.permitted and dock.card.editing


def test_enter_with_text_types_it_as_the_answer_first():
    state = make_state()
    chat = AgentChat(state)
    dock = chat.pending_dock
    assert not dock.enter("text")
    ask_question(state)
    assert dock.answering == "q1"
    assert dock.enter("2021 only")
    assert state.questions["q1"].status == "answered"


def test_decision_record_for_a_question_waiting_on_the_runs_answerer_and_a_skipped_one():
    state = make_state()
    state.apply(ev.ToolCallStart(tool_call_id="q1", tool_name="ask_user_question", run_id="r"))
    state.apply(ev.QuestionAsked(tool_call_id="q1", tool_name="ask_user_question", questions=QUESTIONS, run_id="r", answerable=False))
    assert decision_record(state.questions["q1"]).verdict == "Waits for the run's answerer"

    ask_question(state, "q2")
    state.cancel_question("q2", user="alice")
    assert decision_record(state.questions["q2"]).verdict == "Skipped"


def test_a_card_whose_permitted_raises_is_not_permitted():
    class Broken(ApprovalCard):
        broken = False

        @property
        def permitted(self):
            if self.broken:
                raise RuntimeError("boom")
            return super().permitted

    state = make_state()
    dock = PendingDock(state, approval_factory=lambda r, s: Broken(r, s))
    ask_approval(state)
    dock.card.broken = True
    assert not dock.permitted and not dock.approve()
    assert state.approvals["t1"].status == "pending"


def test_a_refused_resolution_is_shown_on_the_card(monkeypatch):
    state = make_state()
    dock = PendingDock(state)
    ask_approval(state)

    def refuse(*args, **kwargs):
        raise PermissionError("not yours")

    monkeypatch.setattr(state, "resolve_approval", refuse)
    assert not dock.approve()
    assert dock.card.error == "not yours"


def test_a_resolution_that_leaves_the_request_pending_is_not_a_decision(monkeypatch):
    state = make_state()
    dock = PendingDock(state)
    ask_approval(state)
    monkeypatch.setattr(state, "resolve_approval", lambda *args, **kwargs: None)
    assert not dock.approve()
    assert state.approvals["t1"].status == "pending"


def test_the_runners_check_and_a_raising_card_both_refuse_edited_arguments():
    state = make_state()
    dock = PendingDock(state, approval_factory=lambda r, s: ApprovalCard(r, s))
    ask_approval(state)
    card = dock.card
    edit_channel(card, "#data")
    state._decision_check = lambda request, user, args, edited: "no edits"
    assert not dock.approve() and state.approvals["t1"].status == "pending"

    state._decision_check = None
    card._allows = lambda args: 1 / 0
    assert not dock.approve() and state.approvals["t1"].status == "pending"


def test_the_docks_labels_reach_a_factory_built_card():
    state = make_state()
    dock = PendingDock(state, labels={"approve": "Ship it", "approved": "Shipped"}, approval_factory=lambda r, s: ApprovalCard(r, s))
    ask_approval(state)
    assert dock.card.resolved_labels["approve"] == "Ship it"
