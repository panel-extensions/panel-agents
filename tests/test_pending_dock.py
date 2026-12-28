import pytest
from panel.util import edit_readonly

from panel_agents import AgentChat, ApprovalPolicy, ApprovalRule, RunState
from panel_agents import events as ev
from panel_agents.components.approval import ApprovalCard
from panel_agents.components.pending_dock import PendingDock, decision_record
from panel_agents.components.question import QuestionCard

QUESTIONS = [{"header": "Years", "question": "Which years?", "options": [{"label": "2022-2025"}, {"label": "2022-2026"}]}]


def make_state(user=None):
    state = RunState(flush_interval=0)
    state.apply(ev.RunStarted(run_id="r", user=user))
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


def test_allow_for_chat_is_offered_only_where_the_request_allows_it():
    state = make_state()
    dock = PendingDock(state)
    ask_approval(state, "t1")
    assert not dock._actions["t1"][2].visible
    with pytest.raises(ValueError, match="cannot be approved for the rest of the chat"):
        state.resolve_approval("t1", True, for_chat=True)
    assert not dock.approve(for_chat=True) and state.approvals["t1"].status == "pending"

    ask_approval(state, "t2", timestamp=2.0, grant="conv\x1f0\x1fpost")
    dock.step(1)
    deny, approve, more = dock._actions["t2"]
    assert dock.current is state.approvals["t2"] and more.visible
    assert dock._decide("t2", True, for_chat=True)
    assert state.approvals["t2"].for_chat and state.chat_grants == ["conv\x1f0\x1fpost"]
    assert decision_record(state.approvals["t2"]).verdict == "Approved for this chat"


def test_approving_for_the_chat_refuses_edited_arguments():
    state = make_state()
    ask_approval(state, grant="g")
    with pytest.raises(ValueError, match="cannot be approved"):
        state.resolve_approval("t1", True, args={"channel": "#all"}, for_chat=True)


def _when_fails(args):
    raise RuntimeError("boom")


def test_grants_cover_only_their_own_rule_scope_and_clean_match():
    policy = ApprovalPolicy([
        ApprovalRule("post", when=lambda a: a.get("public"), approvers={"admin"}, allow_for_chat=True),
        ApprovalRule("post", allow_for_chat=True),
    ])
    private = policy.grant_key("post", {}, "c1")
    public = policy.grant_key("post", {"public": True}, "c1")
    assert private and public and private != public
    assert not policy.requires_approval("post", {}, grants=[private], scope="c1")
    assert policy.requires_approval("post", {"public": True}, grants=[private], scope="c1")
    assert policy.requires_approval("post", {}, grants=[private], scope="c2")
    assert policy.requires_approval("post", {}, grants=[private])
    assert policy.grant_key("post", {}, None) is None

    changed = ApprovalPolicy([ApprovalRule("post", approvers={"bob"}, allow_for_chat=True)])
    assert changed.requires_approval("post", {}, grants=[private, public], scope="c1")

    failing = ApprovalPolicy([ApprovalRule("post", when=_when_fails, allow_for_chat=True)])
    assert failing.grant_key("post", {}, "c1") is None
    key = ApprovalPolicy([ApprovalRule("post", when=lambda a: True, allow_for_chat=True)]).grant_key("post", {}, "c1")
    assert failing.requires_approval("post", {}, grants=[key], scope="c1")


@pytest.mark.parametrize("pattern", ["*", "save_*", "delete_?", "[sd]hare", "share*"])
def test_allow_for_chat_needs_a_rule_naming_one_tool(pattern):
    with pytest.raises(ValueError, match="naming one tool exactly"):
        ApprovalRule(pattern, allow_for_chat=True)
    policy = ApprovalPolicy([ApprovalRule(pattern), ApprovalRule("search", allow_for_chat=True)])
    for tool in ("save_dashboard", "delete_a", "share", "shared"):
        assert policy.grant_key(tool, {}, "c1") is None


@pytest.mark.parametrize("item", ["approval", "question"])
def test_only_the_requester_decides_and_others_see_it_read_only(item):
    state = make_state(user="alice")
    (ask_approval if item == "approval" else ask_question)(state)
    bob = PendingDock(state, user="bob")
    alice = PendingDock(state, user="alice")

    assert not bob.permitted and alice.permitted
    assert not bob._footer.visible
    assert alice._footer.visible is (item == "approval")
    if item == "approval":
        assert "Waiting for alice" in bob.card._policy.object
        assert not bob.approve() and state.approvals["t1"].status == "pending"
        with pytest.raises(PermissionError):
            state.resolve_approval("t1", False, user="bob")
    else:
        assert not bob.card.cancel() and bob.card.error == "Waiting for alice"
        with pytest.raises(PermissionError):
            state.cancel_question("q1", user="bob")

    state.decided_by = "anyone"
    bob._propagate()
    assert bob.permitted


def test_requester_rule_is_shared_by_every_view_and_the_state():
    state = make_state(user="alice")
    ask_approval(state)
    card = ApprovalCard(state.approvals["t1"], state, user="bob")
    assert not card.permitted and not card.approve()
    assert ApprovalCard(state.approvals["t1"], state, user="alice").permitted
    assert PendingDock(state, user="alice").permitted and not PendingDock(state, user="bob").permitted


def test_unknown_requester_refuses_signed_in_viewers_only_where_requesters_are_recorded():
    anonymous = RunState(flush_interval=0)
    anonymous.apply(ev.RunStarted(run_id="r"))
    ask_approval(anonymous)
    assert anonymous.requester_refusal(anonymous.approvals["t1"], "bob") is None

    shared = make_state(user="alice")
    shared.apply(ev.RunStarted(run_id="r2"))
    shared.apply(ev.ApprovalRequested(tool_call_id="t9", tool_name="post", args={}, run_id="r2"))
    request = shared.approvals["t9"]
    assert shared.requester_refusal(request, None) is None
    assert shared.requester_refusal(request, "bob")
    with pytest.raises(PermissionError):
        shared.resolve_approval("t9", True, user="bob")


def test_hooks_still_refuse_the_requester():
    state = make_state(user="alice")
    ask_approval(state)
    dock = PendingDock(state, user="alice", can_approve=lambda request, user: False)
    assert not dock.permitted and not dock._footer.visible
    dock.can_approve = None
    assert dock.permitted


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
    record = decision_record(state.approvals["t1"], state)
    assert (record.verdict, record.tone, record.detail, record.who) == expected


def test_pending_record_names_whom_it_waits_for():
    state = make_state(user="alice")
    ask_approval(state)
    assert decision_record(state.approvals["t1"], state, "alice").verdict == "Waits for your OK"
    assert decision_record(state.approvals["t1"], state, "bob").verdict == "Waits for alice"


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
    record = decision_record(state.questions["q1"], state)
    assert record.verdict == "Asked" and "2022-2026" in record.detail
    replayed = RunState.from_events(state.events)
    assert decision_record(replayed.questions["q1"], replayed) == record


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
    ask_approval(state, "t1", timestamp=1.0, grant="g")
    ask_approval(state, "t2", timestamp=2.0, grant="g")
    deny_a, approve_a, more_a = dock._actions["t1"]
    assert dock.approve()
    assert dock.current is state.approvals["t2"]

    approve_a.clicks += 1
    deny_a.clicks += 1
    assert not dock._decide("t1", True, for_chat=True)
    assert state.approvals["t2"].status == "pending"
    assert "no longer shown" in dock._error.object


def test_markup_in_names_and_errors_shows_literally():
    state = make_state(user="<img src=x onerror=alert(1)>")
    ask_approval(state)
    dock = PendingDock(state, user="bob")
    policy = dock.card._policy.object
    assert "\\<img" in policy and "<img" not in policy.replace("\\<img", "")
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
    card.pick("Years", "2022-2025")
    assert not card._next.disabled
    card.step(1)
    assert card._views[1].visible and card._back.visible and card._send.visible and not card._next.visible
    card.pick("Region", "EU")
    assert card.submit() and state.questions["q2"].status == "answered"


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
