"""Unit tests for NoticeStack and the stacks AgentChat and AgentDrawer host."""

import asyncio

import pytest

from panel_agents import AgentChat, AgentDrawer, Notice, NoticeAction, NoticeStack, RunState


def _ids(stack):
    return [item["id"] for item in stack.items]


def test_groups_keep_fixed_order_and_arrival_order_within_a_group():
    stack = NoticeStack()
    stack.show("approval", Notice(title="Waiting for your approval"), group="needs_you")
    stack.show("limit", Notice(title="Model limit reached", severity="warning"))
    stack.show("queued", Notice(title="Next: plot it"), group="needs_you")
    stack.show("signin", Notice(title="Sign in to GitHub"))

    assert _ids(stack) == ["limit", "signin", "approval", "queued"]
    assert [item["group"] for item in stack.items] == ["environment", "environment", "needs_you", "needs_you"]


def test_showing_again_updates_in_place():
    stack = NoticeStack()
    stack.show("a", Notice(title="A"))
    stack.show("b", Notice(title="B"))
    stack.show("a", Notice(title="A again", severity="error"))

    assert _ids(stack) == ["a", "b"]
    assert stack.items[0]["title"] == "A again"
    assert stack.items[0]["severity"] == "error"


def test_moving_to_another_group_moves_the_row():
    stack = NoticeStack()
    stack.show("a", Notice(title="A"), group="needs_you")
    stack.show("b", Notice(title="B"), group="needs_you")
    stack.show("a", Notice(title="A"), group="environment")

    assert _ids(stack) == ["a", "b"]
    stack.show("a", Notice(title="A"), group="needs_you")
    assert _ids(stack) == ["b", "a"]


def test_unknown_group_is_refused():
    stack = NoticeStack()
    with pytest.raises(ValueError, match="group must be one of"):
        stack.show("a", Notice(title="A"), group="elsewhere")


def test_custom_group_order():
    stack = NoticeStack(groups=["needs_you", "environment"])
    stack.show("env", Notice(title="Env"))
    stack.show("you", Notice(title="You"), group="needs_you")

    assert _ids(stack) == ["you", "env"]


def test_clear_by_id_group_and_all():
    stack = NoticeStack()
    stack.show("a", Notice(title="A"))
    stack.show("b", Notice(title="B"), group="needs_you")
    stack.show("c", Notice(title="C"), group="needs_you")
    assert stack.visible

    stack.clear("a")
    assert _ids(stack) == ["b", "c"]
    stack.clear(group="needs_you")
    assert _ids(stack) == []
    assert not stack.visible

    stack.show("a", Notice(title="A"))
    stack.clear()
    assert stack.items == []


def test_dismiss_hides_until_content_changes():
    stack = NoticeStack()
    stack.show("limit", Notice(title="Limit reached", text="Using a fallback"))
    stack._handle_msg({"type": "dismiss", "id": "limit", "title": "Limit reached"})
    assert stack.items == []
    assert "limit" in stack

    stack.show("limit", Notice(title="Limit reached", text="Using a fallback"))
    assert stack.items == []

    stack.show("limit", Notice(title="Limit reached", text="Using another fallback"))
    assert _ids(stack) == ["limit"]


def test_cleared_notice_shows_again_after_dismissal():
    stack = NoticeStack()
    stack.show("a", Notice(title="A"))
    stack.dismiss("a")
    stack.clear("a")
    stack.show("a", Notice(title="A"))

    assert _ids(stack) == ["a"]


def test_not_dismissible_ignores_dismiss():
    stack = NoticeStack()
    stack.show("wait", Notice(title="Reconnecting"), dismissible=False)
    stack._handle_msg({"type": "dismiss", "id": "wait", "title": "Reconnecting"})

    assert _ids(stack) == ["wait"]
    assert stack.items[0]["dismissible"] is False


def test_actions_reach_notice_and_stack_callbacks():
    stack = NoticeStack()
    seen, own = [], []
    stack.on_action(lambda kind, payload: seen.append((kind, payload)))
    actions = (NoticeAction(label="Retry"), NoticeAction(label="Model", menu=("a", "b")), NoticeAction(label="Why", details=True))
    stack.show("failed", Notice(title="Failed", severity="error", actions=actions), group="needs_you", on_action=own.append)

    stack._handle_msg({"type": "action", "id": "failed", "title": "Failed", "action": 0, "item": None})
    stack._handle_msg({"type": "action", "id": "failed", "title": "Failed", "action": 1, "item": 1})

    assert [p["label"] for p in own] == ["Retry", "Model"]
    assert own[1] == {"type": "action", "id": "failed", "group": "needs_you", "action": 1, "label": "Model", "item": 1}
    assert [k for k, _ in seen] == ["action", "action"]


@pytest.mark.parametrize("msg", [
    {"type": "action", "id": "failed", "title": "Failed", "action": 5, "item": None},
    {"type": "action", "id": "failed", "title": "Failed", "action": 1, "item": None},
    {"type": "action", "id": "failed", "title": "Failed", "action": 0, "item": 0},
    {"type": "action", "id": "failed", "title": "Failed", "action": 2, "item": None},
    {"type": "action", "id": "failed", "title": "Old title", "action": 0, "item": None},
    {"type": "action", "id": "gone", "title": "Failed", "action": 0, "item": None},
    {"type": "action", "id": 3, "action": 0},
    "not a dict",
])
def test_invalid_messages_are_ignored(msg):
    stack = NoticeStack()
    seen = []
    actions = (NoticeAction(label="Retry"), NoticeAction(label="Model", menu=("a",)), NoticeAction(label="Why", details=True))
    stack.show("failed", Notice(title="Failed", actions=actions), on_action=seen.append)

    stack._handle_msg(msg)

    assert seen == []


def test_dismiss_runs_callbacks():
    stack = NoticeStack()
    own, seen = [], []
    stack.on_action(lambda kind, payload: seen.append(kind))
    stack.show("a", Notice(title="A"), on_dismiss=own.append)
    stack._handle_msg({"type": "dismiss", "id": "a", "title": "A"})

    assert own == [{"type": "dismiss", "id": "a", "group": "environment"}]
    assert seen == ["dismiss"]


def test_expanded_resets_when_no_overflow_is_left():
    stack = NoticeStack(max_visible=1)
    stack.show("a", Notice(title="A"))
    stack.show("b", Notice(title="B"))
    stack.expanded = True
    stack.clear("b")

    assert not stack.expanded


def test_following_stack_mirrors_and_delegates():
    source = NoticeStack()
    follower = NoticeStack(source=source, placement="detached")
    seen = []
    source.show("a", Notice(title="A", actions=(NoticeAction(label="Undo"),)), on_action=seen.append)

    assert follower.items == source.items
    assert follower.visible

    follower._handle_msg({"type": "action", "id": "a", "title": "A", "action": 0, "item": None})
    assert seen[0]["label"] == "Undo"

    follower._handle_msg({"type": "dismiss", "id": "a", "title": "A"})
    assert source.items == [] and follower.items == []

    follower.show("b", Notice(title="B"))
    assert _ids(source) == ["b"]
    follower._set_shown(False)
    assert not follower.visible
    assert follower.items == source.items


def test_agent_chat_docks_notices_above_input():
    chat = AgentChat(state=RunState())
    chat.notices.show("a", Notice(title="A"))

    composer = chat.feed._input_container.objects[0]
    assert list(composer.objects) == [chat.notices, chat.feed._input_layout]
    assert chat.feed.active_widget is chat.feed._widget
    assert chat.notices.visible


def test_agent_chat_queues_next_question_while_running():
    sent = []
    state = RunState()
    chat = AgentChat(state=state, callback=sent.append, add_user_message=False, queue_while_running=True)
    state.running = True
    assert not chat.feed._widget.disabled_enter

    asyncio.run(chat.submit("first"))
    asyncio.run(chat.submit("second"))

    assert chat.queued == "second"
    assert sent == []
    assert chat.notices.items[0]["title"] == "Next: second"
    assert chat.notices.items[0]["group"] == "needs_you"


def test_agent_chat_queued_question_cancelled_by_dismiss():
    state = RunState()
    chat = AgentChat(state=state, callback=lambda text: None, queue_while_running=True)
    state.running = True
    asyncio.run(chat.submit("later"))
    item = chat.notices.items[0]

    chat.notices._handle_msg({"type": "dismiss", "id": item["id"], "title": item["title"]})

    assert chat.queued is None
    assert chat.notices.items == []
    asyncio.run(chat.submit("again"))
    assert chat.notices.items[0]["title"] == "Next: again"


def test_agent_chat_sends_queued_question_when_run_ends(monkeypatch):
    import panel as pn

    sent = []
    state = RunState()
    chat = AgentChat(state=state, callback=sent.append, add_user_message=False, queue_while_running=True)
    monkeypatch.setattr(pn.state, "execute", lambda fn: asyncio.run(fn()))
    state.running = True
    asyncio.run(chat.submit("next one"))

    state.running = False

    assert sent == ["next one"]
    assert chat.queued is None
    assert chat.notices.items == []


def test_agent_chat_without_queue_refuses_while_running():
    sent = []
    state = RunState()
    chat = AgentChat(state=state, callback=sent.append)
    state.running = True

    assert chat.feed._widget.disabled_enter
    asyncio.run(chat.submit("ignored"))
    assert chat.queued is None
    assert sent == []


def test_drawer_shows_chat_notices_detached_while_closed():
    drawer = AgentDrawer(open=False)
    drawer.notices.show("undo", Notice(title="Added to the dashboard"), group="needs_you")
    detached = drawer._detached_notices

    assert drawer.notices is drawer.chat.notices
    assert detached in drawer._layout.objects
    assert detached.placement == "detached"
    assert detached.items == drawer.notices.items
    assert detached.visible

    drawer.open = True
    assert not detached.visible
    drawer.open = False
    assert detached.visible
