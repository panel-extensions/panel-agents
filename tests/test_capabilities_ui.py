import pytest

pytest.importorskip("playwright")

from panel.io.state import state as pn_state
from panel.tests.util import serve_component
from playwright.sync_api import expect

import panel_material_ui as pmui

from panel_agents import AgentChat, ApprovalCard, RunState, SpanView
from panel_agents import events as ev
from panel_agents.capabilities import describe

pytestmark = pytest.mark.ui


@pytest.fixture(autouse=True)
def cleanup_servers():
    try:
        yield
    finally:
        pn_state.reset()


def harness_run(used=6400, window=8000):
    state = RunState(flush_interval=0)
    state.apply(ev.RunStarted(run_id="r1", input="Where does Ada live?", timestamp=1))
    state.add_user_message("Where does Ada live?", run_id="r1")
    state.apply(ev.Usage(model="m", input_tokens=6400, output_tokens=20, run_id="r1", request_id="q1", duration=1.0))
    data = {"used_tokens": used, "window_tokens": window, "fraction": used / window}
    severity, summary = describe("report_context_usage.measured", data)
    state.apply(ev.CapabilityReported(run_id="r1", kind="report_context_usage.measured", severity=severity, summary=summary, data=data))
    severity, summary = describe("detect_loops.nudge")
    state.apply(ev.NoticeInjected(
        run_id="r1", kind="detect_loops.nudge", severity=severity, summary=summary,
        content="Your last 3 calls to `lookup` used the same arguments. <b>Change your approach</b>.",
    ))
    state.apply(ev.TextMessageStart(message_id="m1", run_id="r1"))
    state.apply(ev.TextMessageContent(message_id="m1", delta="Giving up.", run_id="r1"))
    state.apply(ev.TextMessageEnd(message_id="m1", run_id="r1"))
    state.apply(ev.RunFinished(run_id="r1", timestamp=3))
    return state


def test_chat_shows_a_context_gauge_next_to_the_usage_line_and_can_hide_it(page):
    chat = AgentChat(harness_run(), readonly=True, feed_params={"height": 500})
    serve_component(page, chat)

    gauge = page.locator(".run-usage .context-gauge")
    expect(gauge).to_be_visible()
    expect(gauge).to_have_text("80% of 8.0k context")
    expect(gauge).to_have_class("context-gauge warning")
    expect(gauge).to_have_attribute("title", "The last request used 6,400 of the model's 8,000 context tokens")
    fill = gauge.locator(".fill")
    assert 30 <= fill.bounding_box()["width"] <= 34
    expect(page.locator(".run-usage .usage.notices")).to_have_count(0)

    chat.show_context_usage = False
    expect(page.locator(".run-usage .context-gauge")).to_have_count(0)
    expect(page.locator(".run-usage")).to_contain_text("1 request")


def test_chat_lists_notices_under_the_answer_when_asked(page):
    chat = AgentChat(harness_run(), readonly=True, show_notices=True, feed_params={"height": 500})
    serve_component(page, chat)

    notes = page.locator(".run-usage .usage.notices")
    expect(notes).to_have_text("The agent was nudged out of a loop")
    expect(notes).to_have_class("usage notices warning")


def test_span_view_lists_notes_with_what_the_model_was_told_as_plain_text(page):
    view = SpanView(harness_run(), run_id="r1")
    serve_component(page, view)

    expect(page.locator(".sv-context")).to_have_text("80% of 8.0k context")
    note = page.locator(".span-notes details")
    expect(note).to_have_count(1)
    summary = note.locator("summary")
    expect(summary).to_contain_text("The agent was nudged out of a loop")
    content = note.locator(".sv-note-content")
    expect(content).to_be_hidden()
    summary.click()
    expect(content).to_have_text("Your last 3 calls to `lookup` used the same arguments. <b>Change your approach</b>.")
    expect(content.locator("b")).to_have_count(0)


def test_approval_statuses_name_the_reviewer_and_the_timeout(page):
    state = RunState(flush_interval=0)
    state.apply(ev.RunStarted(run_id="r1"))
    for tool_call_id in ("safe", "risky", "slow"):
        state.apply(ev.ApprovalRequested(run_id="r1", tool_call_id=tool_call_id, tool_name="run_sql", args={"id": tool_call_id}, timeout=120))
    cards = pmui.Column(*(ApprovalCard(state.approvals[t], state) for t in ("safe", "risky", "slow")))
    serve_component(page, cards)

    expect(page.get_by_text("Denied automatically if nobody decides within 2 minutes.")).to_have_count(3)

    state.apply(ev.ApprovalResolved(run_id="r1", tool_call_id="safe", approved=True, actor="ApprovalReviewer"))
    state.apply(ev.ApprovalResolved(
        run_id="r1", tool_call_id="slow", approved=False, actor="timeout", reason="Nobody decided within 2 minutes.",
    ))
    expect(page.get_by_text("Denied automatically if nobody decides within 2 minutes.")).to_have_count(1)
    expect(page.get_by_text("Approved", exact=True)).to_be_visible()
    expect(page.get_by_text("run_sql by ApprovalReviewer")).to_be_visible()
    expect(page.get_by_text("Denied", exact=True)).to_be_visible()
    expect(page.get_by_text("“Nobody decided within 2 minutes.”")).to_be_visible()
    expect(page.get_by_text("run_sql automatically")).to_be_visible()
