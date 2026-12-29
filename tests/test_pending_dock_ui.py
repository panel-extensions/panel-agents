import panel as pn
import param
import pytest

pytest.importorskip("playwright")

from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect

from panel_agents import AgentChat, RunState
from panel_agents import events as ev
from panel_agents.components.approval import ApprovalAction, ApprovalCard

pytestmark = pytest.mark.ui


def _chat(page, width=420, height=700, dark=False, **params):
    state = RunState(flush_interval=0)
    chat = AgentChat(state=state, tool_labels={"post": "Post to Slack"}, queue_while_running=True, **params)
    page.set_viewport_size({"width": width + 40, "height": height})
    serve_component(page, pn.ui.Page(main=[pn.ui.Column(chat, width=width, height=height - 100)], dark_theme=dark))
    expect(page.locator("textarea").first).to_be_visible()
    return chat, state


def _ask(state, tool_call_id, timestamp, **params):
    if "r" not in state.runs:
        state.apply(ev.RunStarted(run_id="r"))
    state.apply(ev.ToolCallStart(tool_call_id=tool_call_id, tool_name="post", run_id="r"))
    state.apply(ev.ApprovalRequested(
        tool_call_id=tool_call_id, tool_name="post", args={"channel": f"#{tool_call_id}"}, run_id="r", timestamp=timestamp, **params,
    ))


@pytest.mark.parametrize(("width", "dark"), [(760, False), (360, True)])
def test_approvals_wait_in_the_composer_and_the_box_is_the_reason(page, width, dark):
    chat, state = _chat(page, width=width, dark=dark)
    _ask(state, "t1", 1.0)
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


def test_refused_users_see_the_approval_read_only(page):
    chat, state = _chat(page, can_approve=lambda request, user: False)
    _ask(state, "t1", 1.0)

    dock = page.locator(".pending-dock")
    expect(dock).to_contain_text("You are not permitted to approve or deny this tool call.")
    expect(page.locator(".pending-dock-approve")).to_be_hidden()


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
def test_keys_answer_questions_but_never_decide_approvals_on_a_phone(page, dark):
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
    for key in ("Control+Enter", "Meta+Enter", "Enter", "1"):
        textarea.press(key)
    # A later round trip: anything the keys sent has arrived by the time this text does.
    textarea.press_sequentially("!")
    wait_until(lambda: chat.feed._widget.value_input == "looks fine1!", page)
    assert state.approvals["t1"].status == "pending"
    textarea.fill("looks fine")
    page.locator(".pending-dock-approve button").click()
    wait_until(lambda: state.approvals["t1"].status == "approved", page)
    assert state.approvals["t1"].reason == "looks fine"
    expect(textarea).to_have_value("my draft")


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


class PreviewCard(ApprovalCard):
    """An app's approval card with a preview of its own, a Change action and only the person who asked deciding."""

    asked_by = param.String(default="alice")

    def __init__(self, request=None, state=None, changed=None, **params):
        super().__init__(request=request, state=state, can_approve=lambda r, u: u == self.asked_by, **params)
        self.preview = pn.ui.Typography(f"Posts the chart to {self.request.args['channel']}", css_classes=["app-preview"])
        self.extra_actions = [ApprovalAction("Change", on_decided=changed, description="Pick another channel")]


@pytest.mark.parametrize("user", ["alice", "bob"])
def test_a_custom_approval_card_docks_with_its_preview_and_action(page, user):
    changed = []
    chat, state = _chat(page, approval_factory=lambda request, state: PreviewCard(request, state, changed=changed.append))
    chat.pending_dock.user = user
    _ask(state, "t1", 1.0)

    dock = page.locator(".pending-dock")
    expect(dock.locator(".app-preview")).to_contain_text("Posts the chart to #t1")
    expect(page.locator(".tool-call-card", has_text="Waits for your OK")).to_have_count(1)
    change = dock.locator(".pending-dock-action button", has_text="Change")
    if user == "bob":
        expect(change).to_be_hidden()
        expect(page.locator(".pending-dock-approve")).to_be_hidden()
        return

    textarea = page.locator("textarea").first
    expect(textarea).to_have_attribute("placeholder", "Reason (optional), sent with your decision")
    textarea.fill("wrong channel")
    for key in ("Enter", "1"):
        textarea.press(key)
    textarea.press_sequentially("!")
    wait_until(lambda: chat.feed._widget.value_input == "wrong channel1!", page)
    assert state.approvals["t1"].status == "pending"

    textarea.fill("wrong channel")
    change.click()
    # on_decided runs once the decision went through, so waiting on it covers the status too.
    wait_until(lambda: changed == [state.approvals["t1"]], page)
    assert state.approvals["t1"].status == "denied"
    assert (state.approvals["t1"].reason, state.approvals["t1"].user) == ("wrong channel", "alice")
    expect(dock).to_be_hidden()
    expect(textarea).to_have_value("")


def test_a_view_the_dock_cannot_decide_through_shows_no_controls(page):
    chat, state = _chat(page, approval_factory=lambda request, state: pn.ui.Column(ApprovalCard(request, state)))
    _ask(state, "t1", 1.0)

    dock = page.locator(".pending-dock")
    expect(dock.locator(".pending-dock-unsupported")).to_contain_text("This call cannot be decided here.")
    expect(dock).to_contain_text("Post to Slack?")
    expect(dock.locator("button", has_text="Approve")).to_have_count(0)
    expect(page.locator("button", has_text="Approve")).to_have_count(0)
    assert state.approvals["t1"].status == "pending"
