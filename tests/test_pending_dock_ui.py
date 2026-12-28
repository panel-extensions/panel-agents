import panel as pn
import pytest

pytest.importorskip("playwright")

from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect

from panel_agents import AgentChat, RunState
from panel_agents import events as ev

pytestmark = pytest.mark.ui


def _chat(page, width=420, height=700, dark=False, decided_by="anyone", **params):
    # The test applies runs outside the page's session, so nobody there could decide them as their requester.
    state = RunState(flush_interval=0, decided_by=decided_by)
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
    _ask(state, "t1", 1.0, grant="c\x1f0\x1fpost")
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
    _ask(state, "t1", 1.0, grant="c\x1f0\x1fpost")

    page.get_by_role("button", name="More decisions").click()
    page.get_by_role("menuitem", name="Allow for this chat").click()
    wait_until(lambda: state.chat_grants == ["c\x1f0\x1fpost"], page)
    expect(page.locator(".tool-call-card", has_text="Approved for this chat")).to_have_count(1)

    _ask(state, "t2", 2.0)
    expect(page.locator(".pending-dock")).to_contain_text("Post to Slack?")
    expect(page.get_by_role("button", name="More decisions")).to_be_hidden()


def test_others_see_the_approval_read_only(page):
    chat, state = _chat(page, decided_by="requester")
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


@pytest.mark.parametrize("dark", [False, True])
def test_questions_one_at_a_time_and_paused_follow_ups_on_a_phone(page, dark):
    chat, state = _chat(page, width=350, height=760, dark=dark, callback=lambda text: None)
    state.running = True
    state.apply(ev.RunStarted(run_id="r"))
    textarea = page.locator("textarea").first
    textarea.fill("and per state?")
    textarea.press("Enter")
    expect(page.locator(".notice-stack")).to_contain_text("Next: and per state?")

    questions = [
        {"header": "Years", "question": "Which years?", "options": [{"label": "2022-2025"}, {"label": "2022-2026"}]},
        {"header": "Region", "question": "Which region?", "options": [{"label": "EU"}, {"label": "US"}]},
    ]
    state.apply(ev.ToolCallStart(tool_call_id="q1", tool_name="ask_user_question", run_id="r"))
    state.apply(ev.QuestionAsked(tool_call_id="q1", tool_name="ask_user_question", questions=questions, run_id="r", timestamp=1.0))
    dock = page.locator(".pending-dock")
    expect(dock).to_contain_text("Which years?")
    region = dock.locator("p.MuiTypography-body1", has_text="Which region?")
    expect(region).to_be_hidden()
    expect(dock.locator(".question-step-count")).to_have_text("1 of 2")
    # Options are numbered for the keys, and a single-choice pick moves on by itself.
    dock.get_by_text("1. 2022-2025", exact=True).click()
    expect(region).to_be_visible()
    dock.get_by_text("1. EU", exact=True).click()
    dock.locator(".question-send button").click()
    wait_until(lambda: state.questions["q1"].status == "answered", page)

    _ask(state, "t1", 2.0)
    page.locator(".pending-dock-deny button").click()
    wait_until(lambda: state.approvals["t1"].status == "denied", page)
    expect(page.get_by_text("Paused: and per state?")).to_be_visible()
    box = page.get_by_text("Paused: and per state?").bounding_box()
    assert box["x"] + box["width"] <= 390
    assert chat.queued == ["and per state?"]


@pytest.mark.parametrize("dark", [False, True])
def test_keys_answer_questions_and_decide_approvals_on_a_phone(page, dark):
    chat, state = _chat(page, width=350, height=760, dark=dark)
    textarea = page.locator("textarea").first
    textarea.fill("my draft")
    wait_until(lambda: chat.feed._widget.value_input == "my draft", page)
    state.apply(ev.RunStarted(run_id="r"))
    questions = [
        {"header": "Years", "question": "Which years?", "options": [{"label": "2022-2025"}, {"label": "2022-2026"}]},
        {"header": "Region", "question": "Which region?", "options": [{"label": "EU"}, {"label": "US"}]},
    ]
    state.apply(ev.ToolCallStart(tool_call_id="q1", tool_name="ask_user_question", run_id="r"))
    state.apply(ev.QuestionAsked(tool_call_id="q1", tool_name="ask_user_question", questions=questions, run_id="r", timestamp=1.0))
    dock = page.locator(".pending-dock")
    expect(dock).to_contain_text("Which years?")
    expect(textarea).to_have_value("")
    expect(textarea).to_have_attribute("placeholder", "Type your own answer, or pick one above")

    textarea.click()
    textarea.press("2")
    expect(dock.locator("p.MuiTypography-body1", has_text="Which region?")).to_be_visible()
    textarea.fill("APAC")
    textarea.press("Enter")
    wait_until(lambda: state.questions["q1"].status == "answered", page)
    assert state.questions["q1"].answer_for("Years") == ["2022-2026"]
    assert state.questions["q1"].answer_for("Region") == ["APAC"]
    expect(textarea).to_have_value("my draft")

    _ask(state, "t1", 2.0)
    expect(textarea).to_have_value("")
    textarea.fill("looks fine")
    textarea.press("Escape")
    expect(page.locator(".pending-dock-deny button")).to_be_focused()
    textarea.click()
    textarea.press("Control+Enter")
    wait_until(lambda: state.approvals["t1"].status == "approved", page)
    assert state.approvals["t1"].reason == "looks fine"
    expect(textarea).to_have_value("my draft")


def test_a_held_shortcut_approves_only_the_request_it_was_pressed_at(page):
    chat, state = _chat(page)
    _ask(state, "t1", 1.0)
    _ask(state, "t2", 2.0)
    textarea = page.locator("textarea").first
    expect(page.locator(".pending-dock")).to_contain_text("1 of 2")

    textarea.click()
    page.keyboard.down("Control")
    page.keyboard.down("Enter")
    page.keyboard.down("Enter")
    page.keyboard.up("Enter")
    page.keyboard.up("Control")
    wait_until(lambda: state.approvals["t1"].status == "approved", page)
    # A later round trip: anything the held key sent has arrived by the time this text does.
    textarea.press_sequentially("ok")
    wait_until(lambda: chat.feed._widget.value_input == "ok", page)
    assert state.approvals["t2"].status == "pending"


def test_digits_type_into_a_question_without_options(page):
    chat, state = _chat(page, width=350, height=760)
    state.apply(ev.RunStarted(run_id="r"))
    questions = [{"header": "Year", "question": "What year?", "options": []}]
    state.apply(ev.ToolCallStart(tool_call_id="q1", tool_name="ask_user_question", run_id="r"))
    state.apply(ev.QuestionAsked(tool_call_id="q1", tool_name="ask_user_question", questions=questions, run_id="r", timestamp=1.0))
    textarea = page.locator("textarea").first
    expect(page.locator(".pending-dock")).to_contain_text("What year?")

    textarea.click()
    textarea.press_sequentially("2026")
    expect(textarea).to_have_value("2026")
    textarea.press("Enter")
    wait_until(lambda: state.questions["q1"].status == "answered", page)
    assert state.questions["q1"].answer_for("Year") == ["2026"]


def _blur(page):
    page.evaluate("""() => {
        let node = document.activeElement
        while (node?.shadowRoot?.activeElement) node = node.shadowRoot.activeElement
        node?.blur()
    }""")
    wait_until(lambda: page.evaluate("document.activeElement === document.body"), page)


def test_an_unfocused_shortcut_decides_nothing_while_two_chats_wait(page):
    states = [RunState(flush_interval=0, decided_by="anyone") for _ in range(2)]
    chats = [AgentChat(state=state, tool_labels={"post": "Post to Slack"}) for state in states]
    page.set_viewport_size({"width": 900, "height": 700})
    serve_component(page, pn.ui.Page(main=[pn.ui.Row(*(pn.ui.Column(chat, width=420, height=600) for chat in chats))]))
    textareas = page.locator("textarea:not([aria-hidden])")
    expect(textareas.nth(1)).to_be_visible()
    for state in states:
        _ask(state, "t1", 1.0)
    expect(page.locator(".pending-dock")).to_have_count(2)

    _blur(page)
    page.keyboard.press("Control+Enter")
    # A later round trip: anything the shortcut sent has arrived by the time this text does.
    textareas.first.press_sequentially("ok")
    wait_until(lambda: chats[0].feed._widget.value_input == "ok", page)
    assert [state.approvals["t1"].status for state in states] == ["pending", "pending"]

    textareas.first.press("Control+Enter")
    wait_until(lambda: states[0].approvals["t1"].status == "approved", page)
    assert states[1].approvals["t1"].status == "pending"

    # With one dock left waiting, a key typed with nothing focused is its.
    _blur(page)
    wait_until(lambda: page.evaluate("[...globalThis.__panelAgentsPendingDocks].filter((d) => d.active()).length") == 1, page)
    page.keyboard.press("Control+Enter")
    wait_until(lambda: states[1].approvals["t1"].status == "approved", page)
