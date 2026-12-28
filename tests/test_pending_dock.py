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


def test_allow_for_chat_is_offered_only_where_the_request_allows_it():
    state = make_state()
    dock = PendingDock(state)
    ask_approval(state, "t1")
    assert not dock._actions["t1"][1][2].visible
    with pytest.raises(ValueError, match="cannot be approved for the rest of the chat"):
        state.resolve_approval("t1", True, for_chat=True)
    assert not dock.approve(for_chat=True) and state.approvals["t1"].status == "pending"

    ask_approval(state, "t2", timestamp=2.0, grant="conv\x1f0\x1fpost")
    dock.step(1)
    deny, approve, more = dock._actions["t2"][1]
    assert dock.current is state.approvals["t2"] and more.visible
    assert dock._decide(state.approvals["t2"], True, for_chat=True)
    assert state.approvals["t2"].for_chat and state.chat_grants == ["conv\x1f0\x1fpost"]
    assert decision_record(state.approvals["t2"]).verdict == "Approved for this chat"


def test_approving_for_the_chat_refuses_edited_arguments():
    state = make_state()
    ask_approval(state, grant="g")
    with pytest.raises(ValueError, match="cannot be approved"):
        state.resolve_approval("t1", True, args={"channel": "#all"}, for_chat=True)


def _when_fails(args):
    raise RuntimeError("boom")


def _any_tool(name, tool_def):
    return True


def test_grants_cover_only_their_own_rule_scope_and_clean_match():
    policy = ApprovalPolicy([
        ApprovalRule("post", when=lambda a: a.get("public"), approvers={"admin"}, allow_for_chat=True),
        ApprovalRule("post", allow_for_chat=True),
    ], grantable=_any_tool)
    private = policy.grant_key("post", {}, "c1")
    public = policy.grant_key("post", {"public": True}, "c1")
    assert private and public and private != public
    assert not policy.requires_approval("post", {}, grants=[private], scope="c1")
    assert policy.requires_approval("post", {"public": True}, grants=[private], scope="c1")
    assert policy.requires_approval("post", {}, grants=[private], scope="c2")
    assert policy.requires_approval("post", {}, grants=[private])
    assert policy.grant_key("post", {}, None) is None

    failing = ApprovalPolicy([ApprovalRule("post", when=_when_fails, allow_for_chat=True)], grantable=_any_tool)
    assert failing.grant_key("post", {}, "c1") is None


def _policy_for(approver):
    return ApprovalPolicy([ApprovalRule("post", approvers=lambda request, user: user == approver, allow_for_chat=True)], grantable=_any_tool)


def test_a_replaced_policy_or_rule_never_inherits_a_grant():
    alice = _policy_for("alice")
    grant = alice.grant_key("post", {}, "c1")
    assert not alice.requires_approval("post", {}, grants=[grant], scope="c1")
    # Same factory, same closure name: still a different policy.
    assert _policy_for("bob").requires_approval("post", {}, grants=[grant], scope="c1")
    alice.rules = [ApprovalRule("post", approvers=alice.rules[0].approvers, allow_for_chat=True)]
    assert alice.requires_approval("post", {}, grants=[grant], scope="c1")


def test_a_predicate_is_evaluated_once_and_fails_closed():
    calls = []

    def flaky(args):
        calls.append(1)
        if len(calls) % 2:
            raise RuntimeError("transient")
        return True

    policy = ApprovalPolicy([ApprovalRule("post", when=flaky, allow_for_chat=True)], grantable=_any_tool)
    grant = f"c1\x1f{policy._revision}\x1f{policy.rules[0]._token}\x1fpost"
    # The first evaluation fails, so the call is asked about even though a second one would succeed.
    assert policy.requires_approval("post", {}, grants=[grant], scope="c1")
    assert len(calls) == 1
    assert not policy.requires_approval("post", {}, grants=[grant], scope="c1")


@pytest.mark.parametrize("grantable", [None, lambda name, tool_def: False, lambda name, tool_def: 1 / 0])
@pytest.mark.parametrize("tool", ["save", "delete", "share", "search"])
def test_exact_rules_grant_only_with_a_trusted_capability(tool, grantable):
    policy = ApprovalPolicy([ApprovalRule(tool, allow_for_chat=True)], grantable=grantable)
    assert policy.grant_key(tool, {}, "c1") is None
    assert policy.requires_approval(tool, {}, grants=[f"c1\x1f{policy._revision}\x1f{policy.rules[0]._token}\x1f{tool}"], scope="c1")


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


def test_requesters_are_compared_exactly():
    anonymous = RunState(flush_interval=0)
    anonymous.apply(ev.RunStarted(run_id="r"))
    ask_approval(anonymous)
    request = anonymous.approvals["t1"]
    assert anonymous.requester_refusal(request, None) is None
    assert anonymous.requester_refusal(request, "bob")

    shared = make_state(user="alice")
    shared.apply(ev.RunStarted(run_id="r2"))
    shared.apply(ev.ApprovalRequested(tool_call_id="t9", tool_name="post", args={}, run_id="r2"))
    assert shared.requester_refusal(shared.approvals["t9"], "bob")
    with pytest.raises(PermissionError):
        shared.resolve_approval("t9", True, user="bob")
    ask_approval(shared)
    assert shared.requester_refusal(shared.approvals["t1"], None) == "Waiting for alice"
    shared.decided_by = "anyone"
    assert shared.requester_refusal(shared.approvals["t1"], None) is None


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
    deny_a, approve_a, more_a = dock._actions["t1"][1]
    assert dock.approve()
    assert dock.current is state.approvals["t2"]

    approve_a.clicks += 1
    deny_a.clicks += 1
    assert not dock._decide(state.approvals["t1"], True, for_chat=True)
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


def test_keys_pick_options_and_approve():
    state = make_state()
    ask_approval(state)
    dock = PendingDock(state)
    assert dock._keys.mode == "approval"
    press(dock, key="pick", number=1)
    press(dock, key="approve")
    assert state.approvals["t1"].status == "approved"
    ask_question(state)
    assert dock._keys.mode == ""
    assert PendingDock(state, user="bob")._keys.mode == ""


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
    ask_approval(state, "t1", grant="g")
    deny, approve, more = dock._actions["t1"][1]
    old = state.approvals["t1"]
    state.reset()
    state.apply(ev.RunStarted(run_id="r"))
    ask_approval(state, "t1", grant="g")
    assert dock.current is not old and dock.current.tool_call_id == "t1"

    approve.clicks += 1
    deny.clicks += 1
    assert not dock._decide(old, True, for_chat=True)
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


def test_switching_to_requester_only_hands_the_input_back():
    state = make_state(user="alice")
    state.decided_by = "anyone"
    chat = AgentChat(state)
    chat.pending_dock.user = "bob"
    box = chat.feed._widget
    type_text(box, "draft")
    ask_approval(state)
    type_text(box, "why")
    assert chat.pending_dock.deciding == "t1"
    state.decided_by = "requester"
    dock = chat.pending_dock
    assert not dock.permitted and not dock._footer.visible and dock.deciding is None
    assert box.value_input == "draft"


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
    state = make_state(user="alice")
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


def test_a_key_typed_at_one_request_never_decides_the_next():
    state = make_state()
    ask_approval(state, "a", timestamp=1.0)
    ask_approval(state, "b", timestamp=2.0)
    dock = PendingDock(state)
    typed_at_a = dock._keys.token

    press(dock, key="approve")
    press(dock, token=typed_at_a, key="approve")
    assert state.approvals["a"].status == "approved" and state.approvals["b"].status == "pending"

    ask_approval(state, "c", timestamp=3.0)
    typed_at_b = dock._keys.token
    state.resolve_approval("b", False)
    press(dock, token=typed_at_b, key="approve")
    assert state.approvals["c"].status == "pending"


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


def test_a_request_id_still_pending_is_not_asked_again():
    state = make_state()
    ask_approval(state, "a")
    original = state.approvals["a"]
    dock = PendingDock(state)
    state.apply(ev.ApprovalRequested(tool_call_id="a", tool_name="delete", args={}, run_id="r", timestamp=5.0))

    assert state.approvals["a"] is original and dock.current is original
    assert sum(isinstance(e, ev.ApprovalRequested) for e in state.events) == 1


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
