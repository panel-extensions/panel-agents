import pytest

pytest.importorskip("playwright")

from panel.io.state import state as pn_state
from panel.tests.util import serve_component
from playwright.sync_api import expect

from panel_agents import ApprovalCard, GuardrailLog, RunState
from panel_agents import events as ev

pytestmark = pytest.mark.ui


@pytest.fixture(autouse=True)
def cleanup_servers():
    try:
        yield
    finally:
        pn_state.reset()


def test_guardrail_log_shows_entries_and_keeps_messages_inert(page):
    state = RunState(flush_interval=0)
    log = GuardrailLog(state)
    serve_component(page, log)
    expect(page.get_by_text("No guardrail has fired yet.")).to_be_visible()

    state.apply(ev.RunStarted(run_id="r1"))
    state.apply(ev.GuardrailFired(
        run_id="r1", name="Personal data", message="Redacted <img src=x onerror=alert(1)> **Ada**",
        stage="tool_result", action="replace", tool_name="lookup_customer", timestamp=1,
    ))
    entry = page.locator(".guardrail-entry")
    expect(entry).to_have_count(1)
    expect(entry).to_contain_text("Redacted · Tool result (lookup_customer): Personal data")
    expect(entry).to_contain_text("<img src=x onerror=alert(1)> **Ada**")
    expect(entry.locator("img")).to_have_count(0)
    expect(entry.locator("strong")).to_have_count(0)


def test_escalated_approval_card_shows_the_guardrail_reason(page):
    state = RunState(flush_interval=0)
    state.apply(ev.RunStarted(run_id="r1"))
    state.apply(ev.ApprovalRequested(
        run_id="r1", tool_call_id="c1", tool_name="issue_refund", args={"amount": 900},
        reason="Refund limit: Refunds over 500 EUR need a second pair of eyes.",
    ))
    serve_component(page, ApprovalCard(state.approvals["c1"], state))

    expect(page.get_by_text("Flagged by a guardrail")).to_be_visible()
    expect(page.get_by_text("Refund limit: Refunds over 500 EUR need a second pair of eyes.")).to_be_visible()
