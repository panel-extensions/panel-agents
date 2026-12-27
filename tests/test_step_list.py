"""Unit tests for StepList, StepItem, Notice and NoticeAction."""

import pathlib
import re
import time

import pytest

from panel_agents import Notice, NoticeAction, StepItem, StepList
from panel_agents import events as ev


def test_step_item_coercion_and_serialization():
    step = StepItem(
        id="s1",
        label="Ran a query",
        status="success",
        detail="sales: 12 rows",
        duration=1.25,
        code="SELECT * FROM sales",
        code_label="Copy SQL",
        action_label="View SQL",
        action_icon="code",
    )
    data = step.to_dict()
    assert data == {
        "id": "s1",
        "label": "Ran a query",
        "status": "success",
        "detail": "sales: 12 rows",
        "duration": 1.25,
        "code": "SELECT * FROM sales",
        "code_label": "Copy SQL",
        "action_label": "View SQL",
    }

    from_dict = StepItem.coerce(
        {
            "id": "s2",
            "label": "Loaded data",
            "status": "failed",
            "duration": 0.4,
            "code": "SELECT 1",
            "error": "boom",
            "approval": "Approved by ada",
            "action_label": "Inspect",
            "action_icon": "open_in_new",
        }
    )
    assert from_dict.label == "Loaded data"
    assert from_dict.duration == 0.4
    assert from_dict.code == "SELECT 1"
    assert from_dict.error == "boom"
    assert from_dict.to_dict() == {
        "id": "s2",
        "label": "Loaded data",
        "status": "failed",
        "error": "boom",
        "approval": "Approved by ada",
        "duration": 0.4,
        "code": "SELECT 1",
        "action_label": "Inspect",
        "action_icon": "open_in_new",
    }


def test_step_item_details_diff_and_note_round_trip():
    spec = {
        "id": "s3",
        "label": "Changed top_makers",
        "status": "failed",
        "details": "set_config top_makers",
        "diff": "- top_n: 8\n+ top_n: 6",
        "note": "Retried in a later step, which succeeded.",
    }
    step = StepItem.coerce(spec)
    assert (step.details, step.diff, step.note) == (spec["details"], spec["diff"], spec["note"])
    assert step.to_dict() == spec
    assert "details" not in StepItem(id="s4", label="Plain").to_dict()


def test_step_list_defaults_to_the_log_variant_and_sends_its_options():
    view = StepList(steps=[StepItem(id="s1", label="Read the dashboard", details="read_dashboard")])
    assert view.variant == "log"
    assert view.max_rows == 6
    data = view.get_root().data
    assert data.variant == "log"
    assert data.max_rows == 6
    assert data.steps == [{"id": "s1", "label": "Read the dashboard", "status": "success", "details": "read_dashboard"}]

    legacy = StepList(variant="summary", max_rows=0)
    assert legacy.get_root().data.variant == "summary"
    assert legacy.get_root().data.max_rows == 0
    with pytest.raises(ValueError):
        StepList(variant="cards")
    with pytest.raises(ValueError):
        StepList(max_rows=-1)


def test_step_item_rejects_invalid_status_or_type():
    with pytest.raises(ValueError, match="StepItem.status"):
        StepItem(id="s1", label="x", status="unknown")
    with pytest.raises(TypeError, match="StepItem or dict"):
        StepItem.coerce("not-a-step")  # type: ignore[arg-type]


def test_notice_and_action_coercion():
    notice = Notice.coerce(
        {
            "title": "Out of scope",
            "text": "The table is outside this chat.",
            "severity": "warning",
            "icon": "lock",
            "key": "n-1",
            "details": "table=secret",
            "actions": [
                {"label": "Retry", "variant": "contained", "icon": "refresh"},
                {"label": "Switch model", "menu": ["GPT-5", "Claude"]},
                {"label": "Show details", "variant": "text", "details": True},
            ],
        }
    )
    assert notice.severity == "warning"
    assert notice.icon == "lock"
    assert len(notice.actions) == 3
    assert notice.actions[1].menu == ("GPT-5", "Claude")
    assert notice.to_dict()["actions"][2] == {"label": "Show details", "variant": "text", "details": True}

    existing_action = NoticeAction("Retry")
    assert NoticeAction.coerce(existing_action) is existing_action

    with pytest.raises(ValueError, match="Notice.severity"):
        Notice(title="x", severity="critical")
    with pytest.raises(TypeError, match="Notice or dict"):
        Notice.coerce("not-a-notice")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="NoticeAction.variant"):
        NoticeAction(label="x", variant="dashed")
    with pytest.raises(TypeError, match="NoticeAction or dict"):
        NoticeAction.coerce("not-an-action")  # type: ignore[arg-type]


def test_defaults_and_param_processing():
    now = time.time()
    view = StepList(
        summary="Working",
        status="running",
        started=now,
        steps=[StepItem(id="s1", label="Running query", status="running", started=now)],
        notices=[Notice(title="Heads up", text="Using cached data")],
    )
    assert view.sizing_mode == "stretch_width"
    assert view.margin == 0

    model = view.get_root()
    assert model.data.steps == [{"id": "s1", "label": "Running query", "status": "running", "started": now}]
    assert model.data.notices == [{"severity": "info", "title": "Heads up", "text": "Using cached data"}]
    assert model.data.clock > 0

    # Explicit clock is preserved as-is.
    fixed = StepList(started=100.0, clock=105.0)
    assert fixed.get_root().data.clock == 105.0


def test_messages_reach_callbacks_and_are_validated():
    view = StepList(
        show_trace=True,
        steps=[
            StepItem(id="s1", label="Query", action_label="View SQL"),
            StepItem(id="s2", label="Summarize"),
        ],
        notices=[
            Notice(
                title="Stopped",
                key="k1",
                details="trace",
                actions=(
                    NoticeAction("Retry", variant="contained"),
                    NoticeAction("Retry with", menu=("Model A", "Model B")),
                    NoticeAction("Show details", details=True),
                ),
            ),
        ],
    )
    events = []
    view.on_toggle(lambda opened: events.append(("toggle", opened)))
    view.on_action(lambda kind, msg: events.append((kind, msg)))

    view._handle_msg({"type": "toggle", "open": True})
    view._handle_msg({"type": "step_action", "step": "s1"})
    view._handle_msg({"type": "trace"})
    view._handle_msg({"type": "notice", "notice": 0, "key": "k1", "action": 0, "item": None})
    view._handle_msg({"type": "notice", "notice": 0, "key": "k1", "action": 1, "item": 1})

    assert events == [
        ("toggle", True),
        ("step_action", {"type": "step_action", "step": "s1"}),
        ("trace", {"type": "trace"}),
        ("notice", {"type": "notice", "notice": 0, "action": 0, "item": None, "key": "k1"}),
        ("notice", {"type": "notice", "notice": 0, "action": 1, "item": 1, "key": "k1"}),
    ]


def test_invalid_or_unoffered_messages_are_dropped():
    view = StepList(
        show_trace=False,
        steps=[StepItem(id="s1", label="No link")],
        notices=[
            Notice(
                title="Info",
                key="k1",
                actions=(
                    NoticeAction("Retry"),
                    NoticeAction("Pick", menu=("A",)),
                    NoticeAction("Details", details=True),
                ),
            )
        ],
    )
    events = []
    view.on_action(lambda kind, msg: events.append((kind, msg)))

    for msg in [
        "not-a-dict",
        {"type": "unknown"},
        {"type": "trace"},  # show_trace is False
        {"type": "step_action", "step": "s1"},  # step has no action_label
        {"type": "step_action", "step": 123},  # non-string step id
        {"type": "step_action", "step": "missing"},
        {"type": "notice", "notice": 1, "key": "k1", "action": 0, "item": None},  # out of range
        {"type": "notice", "notice": True, "key": "k1", "action": 0, "item": None},  # bool is not int
        {"type": "notice", "notice": 0, "key": "wrong", "action": 0, "item": None},  # stale key
        {"type": "notice", "notice": 0, "key": "k1", "action": 99, "item": None},  # action out of range
        {"type": "notice", "notice": 0, "key": "k1", "action": 0, "item": 0},  # non-menu given item
        {"type": "notice", "notice": 0, "key": "k1", "action": 1, "item": None},  # menu missing item
        {"type": "notice", "notice": 0, "key": "k1", "action": 1, "item": 5},  # menu item out of range
        {"type": "notice", "notice": 0, "key": "k1", "action": 2, "item": None},  # details is client-only
    ]:
        view._handle_msg(msg)

    assert events == []


def _docs_step_group():
    text = (pathlib.Path(__file__).parents[1] / "docs" / "how-to" / "run-ui.md").read_text()
    (block,) = [b for b in re.findall(r"```python\n(.*?)```", text, re.S) if "class StepListGroup" in b]
    namespace: dict = {}
    exec(block, namespace)
    return namespace


def test_docs_step_group_folds_agent_chat_calls_into_a_step_list():
    namespace = _docs_step_group()
    state, chat = namespace["state"], namespace["chat"]
    state.flush_interval = 0
    state.apply(ev.RunStarted(run_id="r1"))
    for call_id, name, outcome in [("a", "read", "ok"), ("b", "list", "ok"), ("c", "check", None)]:
        state.apply_many([
            ev.ToolCallStart(tool_call_id=call_id, tool_name=name, run_id="r1", timestamp=100.0),
            ev.ToolCallArgs(tool_call_id=call_id, delta="{}", run_id="r1"),
            ev.ToolCallEnd(tool_call_id=call_id, run_id="r1"),
        ])
        if outcome is not None:
            state.apply(ev.ToolCallResult(tool_call_id=call_id, content=outcome, run_id="r1", timestamp=101.0))

    (row,) = [g for g in chat._groups.values() if g.message in chat.feed.objects]
    assert isinstance(row, namespace["StepListGroup"])
    assert row.expanded is False
    steps = row.steps
    assert steps.status == "success"
    assert steps.open is False
    assert [(s.id, s.label, s.status, s.duration, s.details) for s in steps.steps] == [
        ("a", "read", "success", 1.0, "{}"),
        ("b", "list", "success", 1.0, "{}"),
    ]
    assert not any(chat._messages[id(state.tool_calls[c])].visible for c in "ab")
