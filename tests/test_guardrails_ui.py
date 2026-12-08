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


def test_chat_footer_takes_the_colour_of_a_block(page):
    import asyncio
    import threading

    pytest.importorskip("pydantic_ai_harness")
    from pydantic_ai import Agent
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai_harness import GuardrailResult, OutputGuardrail

    from panel_agents import AgentChat
    from panel_agents.adapters.pydantic_ai import AgentRunner, report_guardrail

    async def answer(messages, info):
        yield "Ada lives at 1 Main St"

    def no_addresses(output):
        return GuardrailResult.block("No addresses.")

    agent = Agent(FunctionModel(stream_function=answer), capabilities=[OutputGuardrail(report_guardrail(no_addresses))])
    runner = AgentRunner(agent, RunState(flush_interval=0))
    # The page fixture owns this thread's event loop.
    thread = threading.Thread(target=asyncio.run, args=(runner.run("Where does Ada live?"),))
    thread.start()
    thread.join()
    serve_component(page, AgentChat(runner=runner))

    footer = page.locator(".usage.guardrails")
    expect(footer).to_have_text("1 guardrail fired: Blocked · Answer")
    expect(footer).to_have_class("usage guardrails block")
    expect(footer).to_have_css("color", "rgb(211, 47, 47)")
