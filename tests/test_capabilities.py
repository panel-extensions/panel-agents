import pytest

from panel_agents import AgentChat, ApprovalCard, ApprovalPolicy, ApprovalRule, RunState, SpanView, load_state, register_capability_kind
from panel_agents import events as ev
from panel_agents.capabilities import CAPABILITY_KINDS, context_fraction, describe
from panel_agents.components.capability import context_gauge_html, context_label, notes_summary
from panel_agents.recording import dump_events


@pytest.fixture
def restore_kinds():
    kinds = dict(CAPABILITY_KINDS)
    yield
    CAPABILITY_KINDS.clear()
    CAPABILITY_KINDS.update(kinds)


def measured(used, window, run_id="r1", timestamp=None):
    severity, summary = describe("report_context_usage.measured", {"used_tokens": used, "window_tokens": window})
    params = {"timestamp": timestamp} if timestamp is not None else {}
    return ev.CapabilityReported(
        run_id=run_id, kind="report_context_usage.measured", severity=severity, summary=summary,
        data={"used_tokens": used, "window_tokens": window, "fraction": used / window}, **params,
    )


def nudge(run_id="r1", timestamp=None):
    severity, summary = describe("detect_loops.nudge")
    params = {"timestamp": timestamp} if timestamp is not None else {}
    return ev.NoticeInjected(
        run_id=run_id, kind="detect_loops.nudge", severity=severity, summary=summary,
        content="Your last 3 calls to `lookup` used the same arguments.", **params,
    )


def finished_run(*events, run_id="r1"):
    state = RunState(flush_interval=0)
    state.apply(ev.RunStarted(run_id=run_id, input="Where does Ada live?"))
    state.add_user_message("Where does Ada live?", run_id=run_id)
    state.apply(ev.TextMessageStart(message_id="m1", run_id=run_id))
    state.apply(ev.TextMessageContent(message_id="m1", delta="At 1 Main St.", run_id=run_id))
    state.apply(ev.TextMessageEnd(message_id="m1", run_id=run_id))
    state.apply(ev.Usage(model="m", input_tokens=10, output_tokens=2, run_id=run_id, request_id="q1"))
    state.apply_many(events)
    state.apply(ev.RunFinished(run_id=run_id))
    return state


# Registry


@pytest.mark.parametrize(("kind", "data", "severity", "summary"), [
    ("report_context_usage.measured", {"used_tokens": 5000, "window_tokens": 8000}, "debug", "Context: 5,000 of 8,000 tokens (62%)"),
    ("spend_limits.recorded", {"usd": "0.01", "model": "m", "budgets": [{"name": "default", "warning": False}]}, "debug", "Spent $0.01 on m"),
    ("spend_limits.recorded", {"usd": "0.5", "budgets": [{"name": "month", "warning": True, "remaining_usd": "0.2"}]}, "warning",
     "Spent $0.50; the month budget is nearly spent ($0.20 left)"),
    ("spend_limits.recorded", {"usd": "0.5", "budgets": [{"name": "month", "exhausted": True}]}, "block", "Spent $0.50; the month budget is spent"),
    ("warn_on_cache_busts.cache_bust_detected", {"missed_tokens": 12000}, "warning", "The prompt cache was not used: 12k tokens missed it"),
    ("tool_budgets.refused", {"tool_name": "lookup"}, "warning", "The tool budget refused a call to lookup"),
    ("compaction.applied", {"messages_before": 121, "messages_after": 22}, "info", "The history sent to the model was compacted from 121 to 22 messages"),
    ("compaction.applied", {"messages_before": 9, "messages_after": 9, "messages_changed": 3}, "info",
     "The history sent to the model was compacted: 3 messages shortened"),
    ("detect_loops.nudge", {}, "warning", "The agent was nudged out of a loop"),
    ("warn_near_limits.limit_warning", {}, "warning", "The agent was warned it is near its limits"),
    ("label_cross_model_history.notice", {}, "info", "The agent was told earlier turns came from another model"),
])
def test_known_kinds_have_a_severity_and_summary(kind, data, severity, summary):
    assert describe(kind, data) == (severity, summary)


def test_unknown_kinds_are_kept_with_a_summary_from_their_name():
    assert describe("file_system.file_read") == ("info", "File system: file read")
    assert describe("odd") == ("info", "Odd")


def test_a_summary_that_fails_falls_back_to_the_kind(restore_kinds):
    register_capability_kind("demo.broken", severity="warning", summary=lambda data: data["missing"])
    assert describe("demo.broken", {}) == ("info", "Demo: broken")


def test_registered_kinds_format_their_summary_with_the_data(restore_kinds):
    register_capability_kind("demo.saved", severity="debug", summary="Saved {path}")
    assert describe("demo.saved", {"path": "a.csv"}) == ("debug", "Saved a.csv")
    assert describe("demo.saved", {}) == ("debug", "Saved ?")
    register_capability_kind("spend_limits.recorded", severity="info")
    assert describe("spend_limits.recorded", {"usd": 1})[0] == "info"


def test_register_rejects_unknown_severities():
    with pytest.raises(ValueError, match="severity"):
        register_capability_kind("demo.x", severity="loud")


def test_context_fraction_from_tokens_or_fraction():
    assert context_fraction({"fraction": 0.5}) == 0.5
    assert context_fraction({"used_tokens": 2, "window_tokens": 8}) == 0.25
    assert context_fraction({"used_tokens": 2}) is None


# State and replay


def test_run_keeps_capability_reports_and_notices_and_notes_leave_out_debug():
    state = finished_run(measured(2000, 8000, timestamp=2), nudge(timestamp=3))
    run = state.runs["r1"]
    assert [c.kind for c in run.capabilities] == ["report_context_usage.measured"]
    assert [n.kind for n in run.notices] == ["detect_loops.nudge"]
    assert [n.kind for n in run.notes] == ["detect_loops.nudge"]
    assert run.context_usage.data["used_tokens"] == 2000
    assert state.context_usage is run.context_usage


def test_the_latest_measurement_is_the_runs_context_usage():
    state = finished_run(measured(1000, 8000, timestamp=2), measured(6000, 8000, timestamp=3))
    assert state.runs["r1"].context_usage.data["used_tokens"] == 6000


def test_span_has_notes_context_usage_and_blocking_reports_as_errors():
    block = ev.CapabilityReported(run_id="r1", kind="spend_limits.recorded", severity="block", summary="Budget spent", timestamp=4)
    state = finished_run(measured(2000, 8000, timestamp=2), nudge(timestamp=3), block)
    span = state.span("r1")
    assert [n.kind for n in span.notes] == ["detect_loops.nudge", "spend_limits.recorded"]
    assert span.context_usage.data["window_tokens"] == 8000
    assert [(e.kind, e.message) for e in span.errors] == [("capability", "Budget spent")]


def test_replaying_a_recording_reproduces_reports_notices_and_decisions(tmp_path):
    state = finished_run(measured(2000, 8000), nudge())
    state.apply(ev.ApprovalRequested(run_id="r1", tool_call_id="c1", tool_name="run_sql", timeout=30))
    state.apply(ev.ApprovalResolved(run_id="r1", tool_call_id="c1", approved=True, actor="ApprovalReviewer"))
    path = tmp_path / "run.jsonl"
    dump_events(state.events, path)
    replayed = load_state(path)
    run = replayed.runs["r1"]
    assert [c.kind for c in run.capabilities] == ["report_context_usage.measured"]
    assert run.notices[0].content == "Your last 3 calls to `lookup` used the same arguments."
    request = replayed.approvals["c1"]
    assert (request.status, request.actor, request.timeout) == ("approved", "ApprovalReviewer", 30)


def test_a_decision_made_by_the_run_is_not_checked_against_the_policy():
    state = RunState(flush_interval=0)
    state._decision_check = lambda request, user, args, approved: "Only admins decide."
    state.apply(ev.RunStarted(run_id="r1"))
    state.apply(ev.ApprovalRequested(run_id="r1", tool_call_id="c1", tool_name="run_sql"))
    state.apply(ev.ApprovalResolved(run_id="r1", tool_call_id="c1", approved=True, user="mallory"))
    assert state.approvals["c1"].status == "pending"
    state.apply(ev.ApprovalResolved(run_id="r1", tool_call_id="c1", approved=True, actor="ApprovalReviewer"))
    assert (state.approvals["c1"].status, state.approvals["c1"].actor) == ("approved", "ApprovalReviewer")


# Policy


def test_policy_timeout_and_rule_override():
    policy = ApprovalPolicy(["save_*", ApprovalRule("drop", timeout=5)], timeout=60)
    assert policy.timeout_for("save_x") == 60
    assert policy.timeout_for("drop") == 5
    assert policy.timeout_for("other") == 60
    assert ApprovalPolicy(["save_*"]).timeout_for("save_x") is None
    assert "timeout=60" in repr(policy)


@pytest.mark.parametrize("timeout", [0, -1])
def test_timeouts_must_be_positive(timeout):
    with pytest.raises(ValueError, match="timeout"):
        ApprovalPolicy(timeout=timeout)
    with pytest.raises(ValueError, match="timeout"):
        ApprovalRule("x", timeout=timeout)


# Components


def test_context_gauge_levels_and_label():
    assert context_gauge_html(None) == ""
    low, high, full = measured(1000, 8000), measured(6400, 8000), measured(7900, 8000)
    assert context_label(low) == "12% of 8.0k context"
    assert 'class="context-gauge "' in context_gauge_html(low)
    assert 'class="context-gauge warning"' in context_gauge_html(high)
    assert 'class="context-gauge error"' in context_gauge_html(full)
    assert "1,000 of the model&#x27;s 8,000 context tokens" in context_gauge_html(low)


def test_notes_summary_counts_repeats():
    assert notes_summary([nudge(), nudge()]) == "The agent was nudged out of a loop (2)"


def footer_html(chat, run_id="r1"):
    row = chat._usage_rows.get(run_id)
    if row is None:
        return ""
    pane = row if hasattr(row, "object") else row.objects[0]
    return pane.object


def test_chat_shows_the_context_gauge_by_default_and_hides_it_on_request():
    state = finished_run(measured(2000, 8000))
    chat = AgentChat(state=state)
    assert "context-gauge" in footer_html(chat)
    assert "25% of 8.0k context" in footer_html(chat)
    chat.show_context_usage = False
    assert "context-gauge" not in footer_html(chat)


def test_chat_shows_the_gauge_without_a_usage_line():
    state = finished_run(measured(2000, 8000))
    chat = AgentChat(state=state, show_usage=False)
    assert footer_html(chat).startswith('<div class="usage"><span class="context-gauge')


def test_chat_summarizes_notes_only_when_asked():
    state = finished_run(nudge(), nudge())
    chat = AgentChat(state=state)
    assert "nudged" not in footer_html(chat)
    chat.show_notices = True
    assert '<div class="usage notices warning">The agent was nudged out of a loop (2)</div>' in footer_html(chat)


def test_span_view_lists_notes_as_plain_text_and_hides_their_content_when_redacted():
    notice = nudge()
    notice.content = "<img src=x onerror=alert(1)>"
    state = finished_run(measured(7300, 8000), notice)
    view = SpanView(state, run_id="r1")
    assert view._notes.visible
    assert "&lt;img src=x onerror=alert(1)&gt;" in view._notes.object
    assert "<img" not in view._notes.object
    assert '<span class="sv-context error">91% of 8.0k context</span>' in view._header.object
    redacted = SpanView(state, run_id="r1", redacted=True)
    assert "The agent was nudged out of a loop" in redacted._notes.object
    assert "onerror" not in redacted._notes.object
    view.release()
    redacted.release()


def test_span_view_follows_notes_added_while_open():
    state = RunState(flush_interval=0)
    state.apply(ev.RunStarted(run_id="r1"))
    view = SpanView(state, run_id="r1")
    assert not view._notes.visible
    state.apply(nudge())
    assert view._notes.visible
    view.release()
    state.apply(nudge())
    assert view._notes.object.count("sv-note ") == 1


def test_approval_card_names_what_decided_and_shows_the_timeout():
    state = RunState(flush_interval=0)
    state.apply(ev.RunStarted(run_id="r1"))
    state.apply(ev.ApprovalRequested(run_id="r1", tool_call_id="c1", tool_name="run_sql", timeout=120))
    state.apply(ev.ApprovalRequested(run_id="r1", tool_call_id="c2", tool_name="drop"))
    card, other = ApprovalCard(state.approvals["c1"], state), ApprovalCard(state.approvals["c2"], state)
    assert card._expires.visible and card._expires.object == "Denied automatically if nobody decides within 2 minutes."
    assert not other._expires.visible
    state.apply(ev.ApprovalResolved(run_id="r1", tool_call_id="c1", approved=False, actor="timeout", reason="Nobody decided within 120 s."))
    state.apply(ev.ApprovalResolved(run_id="r1", tool_call_id="c2", approved=True, actor="ApprovalReviewer"))
    text = str(card._layout.objects[0].objects[0].objects[1].object)
    assert "**run\\_sql** automatically at" in text
    assert "by **ApprovalReviewer**" in str(other._layout.objects[0].objects[0].objects[1].object)
