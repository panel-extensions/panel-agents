import json

import pytest

pytest.importorskip("playwright")
pytest.importorskip("pydantic_ai_harness")

from panel.io.state import state as pn_state
from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect
from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest, ToolReturnPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai_harness import AskUser
from pydantic_ai_harness.ask_user import DECLINED

from panel_agents import AgentChat, ApprovalQueue, RunState
from panel_agents import events as ev
from panel_agents.adapters.pydantic_ai import AgentRunner

pytestmark = pytest.mark.ui

QUESTIONS = [{
    "header": "Region",
    "question": "Which region? <b>bold</b> **stars**",
    "options": [{"label": "EU", "description": "European Union"}, {"label": "US"}],
}]


@pytest.fixture(autouse=True)
def cleanup_servers():
    try:
        yield
    finally:
        pn_state.reset()


def asking_runner():
    async def stream(messages, info):
        returns = [p for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)]
        if not returns:
            yield {0: DeltaToolCall(name="ask_user_question", json_args=json.dumps({"questions": QUESTIONS}), tool_call_id="q-1")}
            return
        content = returns[-1].content
        yield f"Answer: {content}" if isinstance(content, str) else f"Answer: {', '.join(content['Region'])}"

    agent = Agent(FunctionModel(stream_function=stream), capabilities=[AskUser(answerer=None)])
    return AgentRunner(agent, RunState(flush_interval=0))


def send(page, text):
    box = page.get_by_placeholder("Ask the agent…")
    box.fill(text)
    box.press("Enter")


def test_answer_a_question_by_choice_in_the_chat(page):
    runner = asking_runner()
    serve_component(page, AgentChat(runner=runner, placeholder="Ask the agent…"))
    send(page, "Build the report")

    card = page.locator(".question-card")
    # The question is model output, shown as plain text.
    expect(card.locator(".question-field").get_by_text("Which region? <b>bold</b> **stars**")).to_be_visible()
    expect(card.get_by_text("European Union")).to_be_visible()
    send_button = card.get_by_role("button", name="Send answer")
    expect(send_button).to_be_disabled()
    card.get_by_label("US").check()
    send_button.click()

    wait_until(lambda: runner.state.runs and not runner.running, page)
    request = runner.state.questions["q-1"]
    assert (request.status, request.answer_for("Region")) == ("answered", ["US"])
    expect(page.get_by_text("Answer: US")).to_be_visible()
    expect(card).to_have_count(0)
    expect(page.locator(".tool-call-card", has_text="Asked")).to_contain_text("Region → US")
    assert len(runner.state.runs) == 1


def test_answer_a_question_with_free_text_in_the_chat(page):
    runner = asking_runner()
    serve_component(page, AgentChat(runner=runner, placeholder="Ask the agent…"))
    send(page, "Build the report")

    card = page.locator(".question-card")
    card.get_by_label("EU").check()
    # The composer's box is the typed answer while the question is docked, and replaces the picked option.
    other = page.get_by_placeholder("Type your own answer, or pick one above")
    other.fill("APAC and Oceania")
    expect(card.get_by_label("EU")).not_to_be_checked()
    other.press("Enter")

    wait_until(lambda: runner.state.runs and not runner.running, page)
    assert runner.state.questions["q-1"].answer_for("Region") == ["APAC and Oceania"]
    expect(page.get_by_text("Answer: APAC and Oceania")).to_be_visible()


def test_skip_a_question_in_the_chat(page):
    runner = asking_runner()
    serve_component(page, AgentChat(runner=runner, placeholder="Ask the agent…"))
    send(page, "Build the report")

    page.locator(".question-card").get_by_role("button", name="Skip").click()
    wait_until(lambda: runner.state.runs and not runner.running, page)
    assert runner.state.questions["q-1"].status == "cancelled"
    expect(page.get_by_text(f"Answer: {DECLINED}")).to_be_visible()
    expect(page.locator(".tool-call-card", has_text="Skipped")).to_have_count(1)


def test_the_approval_queue_lists_questions_with_approvals(page):
    state = RunState(flush_interval=0, decided_by="anyone")
    state.apply_many([
        ev.RunStarted(run_id="r"),
        ev.ApprovalRequested(tool_call_id="a-1", tool_name="drop_table", run_id="r", args={"table": "sales"}),
        ev.QuestionAsked(tool_call_id="q-1", tool_name="ask_user_question", run_id="r", questions=[
            {"header": "Name", "question": "What should the report be called?"},
        ]),
    ])
    serve_component(page, ApprovalQueue(state, user="ann"))

    expect(page.locator(".MuiChip-label").filter(has_text="2")).to_be_visible()
    card = page.locator(".question-card")
    card.locator(".question-text textarea:not([aria-hidden])").fill("Sales Q3")
    card.get_by_role("button", name="Send answer").click()

    wait_until(lambda: state.questions["q-1"].status == "answered", page)
    assert (state.questions["q-1"].answer_for("Name"), state.questions["q-1"].user) == (["Sales Q3"], "ann")
    expect(page.locator(".question-card")).to_have_count(0)
    expect(page.locator(".MuiChip-label").filter(has_text="1")).to_be_visible()


def test_a_refused_user_sees_the_question_read_only_in_the_chat(page):
    runner = asking_runner()
    runner.can_answer = lambda request, user: user == "ann"
    # ann answers on behalf of the anonymous requester.
    runner.state.decided_by = "anyone"
    chat = AgentChat(runner=runner, placeholder="Ask the agent…")
    serve_component(page, chat)
    send(page, "Build the report")

    card = page.locator(".question-card")
    expect(card.get_by_text("You are not permitted to answer these questions.")).to_be_visible()
    expect(card.get_by_text("Which region? <b>bold</b> **stars**")).to_be_visible()
    expect(card.get_by_role("button", name="Send answer")).to_have_count(0)
    expect(card.get_by_role("radio")).to_have_count(0)
    assert runner.state.questions["q-1"].status == "pending"

    runner.state.answer_question("q-1", [{"header": "Region", "selected": ["EU"]}], user="ann")
    wait_until(lambda: runner.state.runs and not runner.running, page)
    expect(page.locator(".tool-call-card", has_text="Asked")).to_contain_text("Region → EU")
