"""Unit tests for StepList, StepItem, Notice and NoticeAction."""

import time

import pytest

from panel_agents import Notice, NoticeAction, StepItem, StepList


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

    # Dict coercion also accepts FlowDash-style title/seconds/sql aliases.
    from_dict = StepItem.coerce(
        {"id": "s2", "title": "Loaded data", "status": "failed", "seconds": 0.4, "sql": "SELECT 1", "error": "boom"}
    )
    assert from_dict.label == "Loaded data"
    assert from_dict.duration == 0.4
    assert from_dict.code == "SELECT 1"
    assert from_dict.error == "boom"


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

    with pytest.raises(ValueError, match="Notice.severity"):
        Notice(title="x", severity="critical")
    with pytest.raises(ValueError, match="NoticeAction.variant"):
        NoticeAction(label="x", variant="dashed")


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
        {"type": "step_action", "step": "missing"},
        {"type": "notice", "notice": 1, "key": "k1", "action": 0, "item": None},  # out of range
        {"type": "notice", "notice": True, "key": "k1", "action": 0, "item": None},  # bool is not int
        {"type": "notice", "notice": 0, "key": "wrong", "action": 0, "item": None},  # stale key
        {"type": "notice", "notice": 0, "key": "k1", "action": 0, "item": 0},  # non-menu given item
        {"type": "notice", "notice": 0, "key": "k1", "action": 1, "item": None},  # menu missing item
        {"type": "notice", "notice": 0, "key": "k1", "action": 1, "item": 5},  # menu item out of range
        {"type": "notice", "notice": 0, "key": "k1", "action": 2, "item": None},  # details is client-only
    ]:
        view._handle_msg(msg)

    assert events == []
