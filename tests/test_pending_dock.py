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


def test_allow_for_chat_is_offered_only_where_the_rule_allows_it():
    state = make_state()
    dock = PendingDock(state)
    ask_approval(state, "t1")
    assert not dock._more.visible
    with pytest.raises(ValueError, match="cannot be approved for the rest of the chat"):
        state.resolve_approval("t1", True, for_chat=True)
    assert not dock.approve(for_chat=True) and state.approvals["t1"].status == "pending"
    assert "cannot be approved" in dock._error.object

    ask_approval(state, "t2", timestamp=2.0, allow_for_chat=True)
    dock.step(1)
    assert dock.current is state.approvals["t2"] and dock._more.visible
    dock._on_more({"label": "Allow for this chat"})
    assert state.approvals["t2"].for_chat and state.allowed_tools == ["post"]
    assert decision_record(state.approvals["t2"]).verdict == "Approved for this chat"


def test_policy_skips_tools_allowed_for_the_chat_only_under_rules_that_allow_it():
    policy = ApprovalPolicy([ApprovalRule("post", when=lambda a: a.get("public"), allow_for_chat=False), ApprovalRule("post", allow_for_chat=True)])
    assert policy.requires_approval("post", {}) and policy.requires_approval("post", {"public": True})
    assert not policy.requires_approval("post", {}, allowed_tools=["post"])
    assert policy.requires_approval("post", {"public": True}, allowed_tools=["post"])


@pytest.mark.parametrize("item", ["approval", "question"])
def test_only_the_requester_decides_and_others_see_it_read_only(item):
    state = make_state(user="alice")
    (ask_approval if item == "approval" else ask_question)(state)
    bob = PendingDock(state, user="bob")
    alice = PendingDock(state, user="alice")

    assert not bob.permitted and alice.permitted
    assert bob.card.policy_message == "Waiting for alice"
    assert not bob._footer.visible
    assert alice._footer.visible is (item == "approval")
    if item == "approval":
        assert not bob.approve() and state.approvals["t1"].status == "pending"
    else:
        assert not bob.card.submit()

    bob.requester_only = False
    assert bob.permitted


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
