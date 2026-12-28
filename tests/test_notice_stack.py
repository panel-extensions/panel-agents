"""Unit tests for NoticeStack and the stacks AgentChat and AgentDrawer host."""

import asyncio

import pytest

from panel_agents import AgentChat, AgentDrawer, Mention, Notice, NoticeAction, NoticeStack, RunState


def _ids(stack):
    return [item["id"] for item in stack.items]


def _rev(stack, id):
    return next(item["rev"] for item in stack.items if item["id"] == id)


def _send(stack, type, id, **msg):
    """Send a browser message for the row drawn under *id*, as the row's click would."""
    stack._handle_msg({"type": type, "id": id, "rev": _rev(stack, id), **msg})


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
    _send(stack, "dismiss", "limit")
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
    _send(stack, "dismiss", "wait")

    assert _ids(stack) == ["wait"]
    assert stack.items[0]["dismissible"] is False


def test_actions_reach_notice_and_stack_callbacks():
    stack = NoticeStack()
    seen, own = [], []
    stack.on_action(lambda kind, payload: seen.append((kind, payload)))
    actions = (NoticeAction(label="Retry"), NoticeAction(label="Model", menu=("a", "b")), NoticeAction(label="Why", details=True))
    stack.show("failed", Notice(title="Failed", severity="error", actions=actions), group="needs_you", on_action=own.append)

    _send(stack, "action", "failed", action=0, item=None)
    _send(stack, "action", "failed", action=1, item=1)

    assert [p["label"] for p in own] == ["Retry", "Model"]
    assert own[1] == {"type": "action", "id": "failed", "group": "needs_you", "action": 1, "label": "Model", "item": 1}
    assert [k for k, _ in seen] == ["action", "action"]


@pytest.mark.parametrize("msg", [
    {"type": "action", "id": "failed", "action": 5, "item": None},
    {"type": "action", "id": "failed", "action": 1, "item": None},
    {"type": "action", "id": "failed", "action": 0, "item": 0},
    {"type": "action", "id": "failed", "action": 2, "item": None},
    {"type": "action", "id": "failed", "action": 0, "item": None, "rev": "stale"},
    {"type": "action", "id": "failed", "action": 0, "item": None, "rev": None},
    {"type": "action", "id": "gone", "action": 0, "item": None},
    {"type": "action", "id": 3, "action": 0},
    "not a dict",
])
def test_invalid_messages_are_ignored(msg):
    stack = NoticeStack()
    seen = []
    actions = (NoticeAction(label="Retry"), NoticeAction(label="Model", menu=("a",)), NoticeAction(label="Why", details=True))
    stack.show("failed", Notice(title="Failed", actions=actions), on_action=seen.append)
    if isinstance(msg, dict) and "rev" not in msg:
        msg = {**msg, "rev": _rev(stack, "failed")}

    stack._handle_msg(msg)

    assert seen == []


@pytest.mark.parametrize("replacement", [
    Notice(title="Add", actions=(NoticeAction(label="Add table_b"),)),
    Notice(title="Add", key="b", actions=(NoticeAction(label="Add table_a"),)),
    Notice(title="Add", severity="warning", actions=(NoticeAction(label="Add table_a"),)),
])
def test_click_on_a_replaced_row_is_ignored(replacement):
    stack = NoticeStack()
    seen = []
    stack.show("add", Notice(title="Add", actions=(NoticeAction(label="Add table_a"),)), on_action=seen.append)
    drawn = _rev(stack, "add")
    stack.show("add", replacement, on_action=seen.append)

    stack._handle_msg({"type": "action", "id": "add", "rev": drawn, "action": 0, "item": None})
    assert seen == []
    _send(stack, "action", "add", action=0, item=None)
    assert [p["label"] for p in seen] == [replacement.actions[0].label]


def test_dismissed_or_hidden_notice_ignores_clicks_and_second_dismissal():
    stack = NoticeStack()
    calls = []
    stack.on_action(lambda kind, payload: calls.append(kind))
    stack.show(
        "a", Notice(title="A", actions=(NoticeAction(label="Go"),)),
        on_action=lambda p: calls.append("own_action"), on_dismiss=lambda p: calls.append("own_dismiss"),
    )
    rev = _rev(stack, "a")
    stack.dismiss("a")
    stack.dismiss("a")
    stack._handle_msg({"type": "dismiss", "id": "a", "rev": rev})
    stack._handle_msg({"type": "action", "id": "a", "rev": rev, "action": 0, "item": None})
    assert calls == ["own_dismiss", "dismiss"]

    stack.show("b", Notice(title="B", actions=(NoticeAction(label="Go"),)), group="needs_you", on_action=calls.append)
    rev = _rev(stack, "b")
    stack.groups = ["environment"]
    stack._handle_msg({"type": "action", "id": "b", "rev": rev, "action": 0, "item": None})
    stack.dismiss("b")
    assert calls == ["own_dismiss", "dismiss"]


def test_dismiss_runs_callbacks():
    stack = NoticeStack()
    own, seen = [], []
    stack.on_action(lambda kind, payload: seen.append(kind))
    stack.show("a", Notice(title="A"), on_dismiss=own.append)
    _send(stack, "dismiss", "a")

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

    _send(follower, "action", "a", action=0, item=None)
    assert seen[0]["label"] == "Undo"

    _send(follower, "dismiss", "a")
    assert source.items == [] and follower.items == []

    follower.show("b", Notice(title="B"))
    assert _ids(source) == ["b"]
    follower._set_shown(False)
    assert not follower.visible
    assert follower.items == source.items


def test_follower_delegates_clear_get_and_dismiss():
    source = NoticeStack()
    follower = NoticeStack(source=source, placement="detached")
    follower.show("a", Notice(title="A"))
    follower.show("b", Notice(title="B"))

    assert follower.get("a").title == "A"
    assert follower.get("missing") is None
    assert "a" in follower
    follower.dismiss("a")
    assert _ids(source) == ["b"]
    follower.clear("b")
    assert source.items == [] and follower.items == []


def test_follower_collapses_when_overflow_ends_and_on_max_visible():
    source = NoticeStack()
    follower = NoticeStack(source=source, placement="detached")
    for i in "abc":
        source.show(i, Notice(title=i))
    follower.expanded = True
    source.clear("b")
    source.clear("c")
    assert not follower.expanded

    source.show("b", Notice(title="b"))
    source.show("c", Notice(title="c"))
    follower.expanded = True
    follower.max_visible = 3
    assert not follower.expanded


def test_follower_rewires_to_a_new_source():
    first, second = NoticeStack(), NoticeStack()
    follower = NoticeStack(source=first)
    first.show("a", Notice(title="A"))
    follower.source = second
    second.show("b", Notice(title="B"))
    first.show("c", Notice(title="C"))

    assert _ids(follower) == ["b"]
    follower.groups = ["needs_you"]
    assert _ids(follower) == ["b"]
    follower.source = None
    assert follower.items == []


@pytest.mark.parametrize("cycle", ["self", "mutual"])
def test_source_cycles_are_refused(cycle):
    a = NoticeStack()
    b = NoticeStack(source=a)
    with pytest.raises(ValueError, match="lead back"):
        if cycle == "self":
            a.source = a
        else:
            a.source = b
    assert a.source is None
    a.show("x", Notice(title="X"))
    assert _ids(b) == ["x"]


def test_source_must_be_a_notice_stack():
    stack = NoticeStack()
    with pytest.raises(ValueError):
        stack.source = RunState()
    assert stack.source is None


def test_placement_can_change_at_runtime():
    stack = NoticeStack()
    stack.styles = {"z-index": "1", "margin-bottom": "-14px"}
    stack.bottom = 40
    assert stack.styles == {"z-index": "1", "margin-bottom": "-14px"}

    stack.placement = "detached"
    assert (stack.sizing_mode, stack.width, stack.height) == ("fixed", 0, 0)
    assert stack.styles["position"] == "fixed" and stack.styles["bottom"] == "40px"

    stack.placement = "attached"
    assert stack.sizing_mode == "stretch_width"
    assert "position" not in stack.styles and stack.styles["margin-bottom"] == "-14px"


def test_agent_chat_docks_notices_above_input():
    chat = AgentChat(state=RunState())
    chat.notices.show("a", Notice(title="A"))

    composer = chat.feed._input_container.objects[0]
    assert list(composer.objects) == [chat.notices, chat.pending_dock.__panel__(), chat.feed._input_layout]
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

    assert chat.queued == ["first", "second"]
    assert sent == []
    assert [item["title"] for item in chat.notices.items] == ["Next: first", "Next: second"]
    assert {item["group"] for item in chat.notices.items} == {"needs_you"}


def test_agent_chat_queued_question_cancelled_by_dismiss():
    state = RunState()
    chat = AgentChat(state=state, callback=lambda text: None, queue_while_running=True)
    state.running = True
    asyncio.run(chat.submit("later"))
    item = chat.notices.items[0]

    _send(chat.notices, "dismiss", item["id"])

    assert chat.queued == []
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
    assert chat.queued == []
    assert chat.notices.items == []


def test_agent_chat_without_queue_refuses_while_running():
    sent = []
    state = RunState()
    chat = AgentChat(state=state, callback=sent.append)
    state.running = True

    assert chat.feed._widget.disabled_enter
    asyncio.run(chat.submit("ignored"))
    assert chat.queued == []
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


def _queued_chat(monkeypatch, **params):
    import panel as pn

    sent = []
    state = RunState()
    chat = AgentChat(state=state, callback=sent.append, add_user_message=False, queue_while_running=True, **params)
    monkeypatch.setattr(pn.state, "execute", lambda fn: asyncio.run(fn()))
    state.running = True
    return chat, state, sent


def test_agent_chat_cancel_queued():
    state = RunState()
    chat = AgentChat(state=state, callback=lambda text: None, queue_while_running=True)
    state.running = True
    asyncio.run(chat.submit("later"))
    chat.cancel_queued()

    assert chat.queued == []
    assert chat.notices.items == []


@pytest.mark.parametrize("clear", [{"id": "agent-chat-queued-1"}, {"group": "needs_you"}, {}])
def test_agent_chat_clearing_the_queued_notice_drops_the_question(monkeypatch, clear):
    chat, state, sent = _queued_chat(monkeypatch)
    asyncio.run(chat.submit("ghost question"))

    chat.notices.clear(**clear)
    assert chat.queued == []
    state.running = False
    assert sent == []


def test_agent_chat_queued_question_keeps_its_mentions_only(monkeypatch):
    chat, state, sent = _queued_chat(monkeypatch)
    chat.mentions = [Mention("TableA")]
    asyncio.run(chat.submit("plot it"))
    assert chat.mentions == []
    assert chat.queued == ["@TableA plot it"]

    chat.mentions = [Mention("TableB")]
    state.running = False

    assert sent == ["@TableA plot it"]
    assert [m.label for m in chat.mentions] == ["TableB"]


def test_agent_chat_stop_pauses_the_queued_questions(monkeypatch):
    class Runner:
        def __init__(self, state):
            self.state, self.runs = state, []

        def run(self, text):
            self.runs.append(text)

        def cancel(self):
            self.state.running = False

    state = RunState()
    runner = Runner(state)
    import panel as pn

    monkeypatch.setattr(pn.state, "execute", lambda fn: asyncio.run(fn()))
    chat = AgentChat(state=state, runner=runner, queue_while_running=True)
    state.running = True
    asyncio.run(chat.submit("queued before stop"))

    chat._on_stop()

    assert runner.runs == []
    assert chat.paused and chat.queued == ["queued before stop"]
    row = chat.notices.items[0]
    assert row["title"] == "Paused: queued before stop"
    assert [a["label"] for a in row["actions"]] == ["Send", "Edit"]

    _send(chat.notices, "action", row["id"], action=0)
    assert runner.runs == ["queued before stop"] and not chat.paused and chat.queued == []


def _run_starting_chat(monkeypatch):
    import panel as pn

    sent = []
    state = RunState()

    def callback(text):
        sent.append(text)
        state.running = True

    chat = AgentChat(state=state, callback=callback, add_user_message=False, queue_while_running=True)
    monkeypatch.setattr(pn.state, "execute", lambda fn: asyncio.run(fn()))
    state.running = True
    return chat, state, sent


def test_agent_chat_sends_queued_questions_one_run_at_a_time(monkeypatch):
    chat, state, sent = _run_starting_chat(monkeypatch)
    asyncio.run(chat.submit("first"))
    asyncio.run(chat.submit("second"))

    state.running = False
    assert sent == ["first"]
    assert chat.queued == ["second"]

    state.running = False
    assert sent == ["first", "second"]
    assert chat.queued == []


def test_agent_chat_sends_the_queue_on_after_a_callback_that_starts_no_run(monkeypatch):
    chat, state, sent = _queued_chat(monkeypatch)
    for text in ("a", "b", "c"):
        asyncio.run(chat.submit(text))
    state.running = False
    assert sent == ["a", "b", "c"] and chat.queued == []


def test_agent_chat_dismissing_the_edited_head_sends_the_rest(monkeypatch):
    chat, state, sent = _run_starting_chat(monkeypatch)
    asyncio.run(chat.submit("draft"))
    asyncio.run(chat.submit("then this"))
    chat.edit_queued(0)
    state.running = False
    assert sent == []

    _send(chat.notices, "dismiss", chat.notices.items[0]["id"])

    assert sent == ["then this"] and chat.queued == []
    assert chat.feed._widget.value_input == ""


def test_agent_chat_removes_one_queued_question_by_its_row():
    state = RunState()
    chat = AgentChat(state=state, callback=lambda text: None, queue_while_running=True)
    state.running = True
    for text in ("a", "b", "c"):
        asyncio.run(chat.submit(text))

    _send(chat.notices, "dismiss", chat.notices.items[1]["id"])

    assert chat.queued == ["a", "c"]
    assert [item["title"] for item in chat.notices.items] == ["Next: a", "Next: c"]


def test_agent_chat_edits_a_queued_question_in_place(monkeypatch):
    chat, state, sent = _queued_chat(monkeypatch)
    for text in ("a", "b", "c"):
        asyncio.run(chat.submit(text))
    row = chat.notices.items[1]
    assert row["actions"][0]["label"] == "Edit"

    _send(chat.notices, "action", row["id"], action=0)

    assert chat.feed._widget.value_input == "b"
    assert [item["title"] for item in chat.notices.items] == ["Next: a", "Editing: b", "Next: c"]
    asyncio.run(chat.submit("b, but by region"))

    assert chat.queued == ["a", "b, but by region", "c"]
    assert [item["title"] for item in chat.notices.items] == ["Next: a", "Next: b, but by region", "Next: c"]
    assert sent == []


def test_agent_chat_waits_for_the_edit_of_the_next_question(monkeypatch):
    chat, state, sent = _queued_chat(monkeypatch)
    asyncio.run(chat.submit("draft"))
    chat.edit_queued(0)

    state.running = False
    assert sent == []

    asyncio.run(chat.submit("final"))
    assert sent == ["final"]
    assert chat.queued == []


@pytest.mark.parametrize("paused", [False, True])
def test_a_new_conversation_drops_the_previous_chats_follow_ups(monkeypatch, paused):
    import panel as pn

    from panel_agents import events as ev

    sent = []
    state = RunState(flush_interval=0)
    drawer = AgentDrawer(state=state, chat_params={"callback": sent.append, "add_user_message": False, "queue_while_running": True})
    chat = drawer.chat
    monkeypatch.setattr(pn.state, "execute", lambda fn: asyncio.run(fn()))
    state.apply(ev.RunStarted(run_id="r"))
    asyncio.run(chat.submit("A"))
    asyncio.run(chat.submit("B"))
    if paused:
        chat._pause()
    chat.edit_queued(0)
    state.apply(ev.RunFinished(run_id="r"))
    assert sent == []

    drawer.new_conversation()

    assert chat.queued == [] and not chat.paused and chat.notices.items == []
    assert chat.feed._widget.value_input == ""
    asyncio.run(chat.submit("fresh"))
    assert sent == ["fresh"]


def test_clearing_the_edited_head_through_the_notices_sends_the_rest(monkeypatch):
    chat, state, sent = _run_starting_chat(monkeypatch)
    asyncio.run(chat.submit("A"))
    asyncio.run(chat.submit("B"))
    chat.edit_queued(0)
    state.running = False
    assert sent == []

    chat.notices.clear(chat.notices.items[0]["id"])

    assert sent == ["B"] and chat.queued == []
    assert chat.feed._widget.value_input == ""


def test_a_fresh_message_waits_behind_the_queue_being_sent(monkeypatch):
    import panel as pn

    sent = []
    state = RunState()
    held = {}

    async def callback(text):
        sent.append(text)
        if text == "A":
            # Still sending A, without a run marking it: the person sends C meanwhile.
            await chat.submit("C")

    chat = AgentChat(state=state, callback=callback, add_user_message=False, queue_while_running=True)
    monkeypatch.setattr(pn.state, "execute", lambda fn: held.setdefault("next", fn))
    state.running = True
    asyncio.run(chat.submit("A"))
    asyncio.run(chat.submit("B"))
    state.running = False
    asyncio.run(held.pop("next")())

    assert sent == ["A", "B", "C"] and chat.queued == []


def _drawer_chat(monkeypatch, callback, execute=None):
    import panel as pn

    state = RunState(flush_interval=0)
    drawer = AgentDrawer(state=state, chat_params={"callback": callback, "add_user_message": False, "queue_while_running": True})
    monkeypatch.setattr(pn.state, "execute", execute or (lambda fn: asyncio.run(fn())))
    return drawer, drawer.chat, state


def test_a_new_conversation_drops_the_follow_ups_of_a_callback_that_records_no_runs(monkeypatch):
    sent = []
    drawer, chat, state = _drawer_chat(monkeypatch, sent.append)
    state.running = True
    asyncio.run(chat.submit("A"))
    asyncio.run(chat.submit("B"))
    chat.edit_queued(0)
    state.running = False
    assert sent == [] and not state.runs

    drawer.new_conversation()

    assert chat.queued == [] and chat.notices.items == []
    asyncio.run(chat.submit("fresh"))
    assert sent == ["fresh"]


def test_a_message_sent_before_a_new_conversation_is_not_sent_into_it(monkeypatch):
    from types import SimpleNamespace

    sent, held = [], []
    drawer, chat, state = _drawer_chat(monkeypatch, sent.append, execute=held.append)
    chat._on_submit(SimpleNamespace(new="old"))
    drawer.new_conversation()
    for fn in held:
        asyncio.run(fn())
    assert sent == [] and chat.queued == []


class _Failed(Exception):
    pass


@pytest.mark.parametrize("ending", ["returns", "raises", "is cancelled"])
def test_the_first_message_of_a_new_conversation_runs_once_after_an_old_send_ends(monkeypatch, ending):
    sent, tasks = [], []

    async def scenario():
        release = asyncio.Event()

        async def callback(text):
            sent.append(text)
            if text == "A":
                await release.wait()
                if ending == "raises":
                    raise _Failed

        drawer, chat, state = _drawer_chat(
            monkeypatch, callback, execute=lambda fn: tasks.append(asyncio.get_running_loop().create_task(fn())),
        )
        state.running = True
        await chat.submit("A")
        await chat.submit("B")
        state.running = False
        while sent != ["A"]:
            await asyncio.sleep(0)

        drawer.new_conversation()
        await chat.submit("fresh")
        if ending == "is cancelled":
            tasks[0].cancel()
        release.set()
        while not all(task.done() for task in tasks):
            await asyncio.gather(*tasks, return_exceptions=True)
        if ending == "raises":
            assert isinstance(tasks[0].exception(), _Failed)
        return chat

    chat = asyncio.run(scenario())
    assert sent == ["A", "fresh"]
    assert chat.queued == []
