import panel as pn
import pytest

pytest.importorskip("playwright")

from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect

from panel_agents import AgentChat, RunState
from panel_agents import events as ev

pytestmark = pytest.mark.ui


def _chat(page, width=420, height=700, dark=False, **params):
    state = RunState(flush_interval=0)
    chat = AgentChat(state=state, tool_labels={"post": "Post to Slack"}, queue_while_running=True, **params)
    page.set_viewport_size({"width": width + 40, "height": height})
    serve_component(page, pn.ui.Page(main=[pn.ui.Column(chat, width=width, height=height - 100)], dark_theme=dark))
    expect(page.locator("textarea").first).to_be_visible()
    return chat, state


def _ask(state, tool_call_id, timestamp, user=None, **params):
    if "r" not in state.runs:
        state.apply(ev.RunStarted(run_id="r", user=user))
    state.apply(ev.ToolCallStart(tool_call_id=tool_call_id, tool_name="post", run_id="r"))
    state.apply(ev.ApprovalRequested(
        tool_call_id=tool_call_id, tool_name="post", args={"channel": f"#{tool_call_id}"}, run_id="r", timestamp=timestamp, **params,
    ))


@pytest.mark.parametrize(("width", "dark"), [(760, False), (360, True)])
def test_approvals_wait_in_the_composer_and_the_box_is_the_reason(page, width, dark):
    chat, state = _chat(page, width=width, dark=dark)
    _ask(state, "t1", 1.0, allow_for_chat=True)
    _ask(state, "t2", 2.0)

    dock = page.locator(".pending-dock")
    expect(dock).to_contain_text("Post to Slack?")
    expect(dock).to_contain_text("1 of 2")
    expect(page.locator(".tool-call-card", has_text="Waits for your OK")).to_have_count(2)
    textarea = page.locator("textarea").first
    expect(textarea).to_have_attribute("placeholder", "Reason (optional), sent with your decision")
    dock_box, input_box = dock.bounding_box(), textarea.bounding_box()
    assert dock_box["y"] + dock_box["height"] <= input_box["y"] + 2
    assert dock_box["width"] <= width

    textarea.fill("wrong channel")
    textarea.press("Enter")
    page.locator(".pending-dock-deny button").click()
    wait_until(lambda: state.approvals["t1"].status == "denied", page)
    assert state.approvals["t1"].reason == "wrong channel"
    expect(textarea).to_have_value("")
    expect(dock).not_to_contain_text("1 of 2")
    expect(page.locator(".tool-call-card", has_text="Denied")).to_contain_text("wrong channel")

    page.locator(".pending-dock-approve button").click()
    wait_until(lambda: state.approvals["t2"].status == "approved", page)
    expect(dock).to_be_hidden()
    expect(textarea).to_have_attribute("placeholder", "Ask the agent…")


def test_allow_for_chat_sits_in_the_more_menu(page):
    chat, state = _chat(page)
    _ask(state, "t1", 1.0, allow_for_chat=True)

    page.get_by_role("button", name="More decisions").click()
    page.get_by_role("menuitem", name="Allow for this chat").click()
    wait_until(lambda: state.allowed_tools == ["post"], page)
    expect(page.locator(".tool-call-card", has_text="Approved for this chat")).to_have_count(1)

    _ask(state, "t2", 2.0)
    expect(page.locator(".pending-dock")).to_contain_text("Post to Slack?")
    expect(page.get_by_role("button", name="More decisions")).to_be_hidden()


def test_others_see_the_approval_read_only(page):
    chat, state = _chat(page)
    _ask(state, "t1", 1.0, user="alice")

    dock = page.locator(".pending-dock")
    expect(dock).to_contain_text("Waiting for alice")
    expect(page.locator(".pending-dock-approve")).to_be_hidden()
    expect(page.locator(".tool-call-card")).to_contain_text("Waits for alice")


def test_queued_follow_ups_are_edited_in_place_on_a_phone(page):
    chat, state = _chat(page, width=350, height=844)
    state.running = True
    textarea = page.locator("textarea").first
    for text in ("split by region", "and by year"):
        textarea.fill(text)
        textarea.press("Enter")
    rows = page.locator(".pa-ns-row")
    expect(rows).to_have_count(2)

    rows.nth(0).get_by_role("button", name="Edit").click()
    expect(textarea).to_have_value("split by region")
    expect(rows.nth(0)).to_contain_text("Editing: split by region")
    textarea.fill("split by state")
    textarea.press("Enter")
    expect(rows.nth(0)).to_contain_text("Next: split by state")
    wait_until(lambda: chat.queued == ["split by state", "and by year"], page)
