import panel_material_ui as pmui
import pytest

pytest.importorskip("playwright")

from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect

from panel_agents import AgentChat, AgentDrawer, Notice, NoticeAction, RunState

pytestmark = pytest.mark.ui

LIMIT = Notice(title="Model limit reached", text="Answers use a smaller model", severity="warning")
SCOPE = Notice(
    title="Needs a table outside this chat", text="Add it or ask in a new chat",
    actions=(NoticeAction(label="Add table", variant="contained"), NoticeAction(label="Ask in a new chat", variant="text")),
)
APPROVAL = Notice(title="Waiting for your approval", text="Remove a tile", actions=(NoticeAction(label="Review"),))


def _chat(page, width=420):
    chat = AgentChat(state=RunState())
    page.set_viewport_size({"width": width + 40, "height": 700})
    serve_component(page, pmui.Column(chat, width=width, height=600))
    expect(page.locator("textarea").first).to_be_visible()
    return chat


def test_stack_collapses_past_two_rows_and_keeps_group_order(page):
    chat = _chat(page)
    chat.notices.show("approval", APPROVAL, group="needs_you")
    chat.notices.show("scope", SCOPE, group="needs_you")
    chat.notices.show("limit", LIMIT)

    rows = page.locator(".pa-ns-row")
    expect(rows).to_have_count(2)
    expect(rows.nth(0)).to_have_attribute("data-id", "limit")
    expect(rows.nth(1)).to_have_attribute("data-id", "approval")
    more = page.locator(".pa-ns-more")
    expect(more).to_contain_text("1 more")
    expect(more).to_contain_text("Needs a table outside this chat")

    page.get_by_role("button", name="Show", exact=True).click()
    expect(rows).to_have_count(3)
    wait_until(lambda: chat.notices.expanded, page)
    page.get_by_role("button", name="Show fewer").click()
    expect(rows).to_have_count(2)


def test_last_row_tucks_under_the_input(page):
    chat = _chat(page)
    chat.notices.show("limit", LIMIT)
    row = page.locator(".pa-ns-row")
    expect(row).to_be_visible()
    composer = page.locator(".MuiInputBase-root").first

    row_box, input_box = row.bounding_box(), composer.bounding_box()
    assert row_box["y"] + row_box["height"] > input_box["y"]
    assert row_box["x"] > input_box["x"]
    assert row_box["x"] + row_box["width"] < input_box["x"] + input_box["width"]
    # The text of the row stays above the input.
    title_box = page.locator(".pa-ns-title").bounding_box()
    assert title_box["y"] + title_box["height"] < input_box["y"]


def test_dismiss_hides_until_content_changes_and_actions_reach_python(page):
    chat = _chat(page)
    clicked = []
    chat.notices.show("scope", SCOPE, group="needs_you", on_action=clicked.append)
    chat.notices.show("limit", LIMIT)

    page.get_by_role("button", name="Add table").click()
    wait_until(lambda: [p["label"] for p in clicked] == ["Add table"], page)

    page.get_by_role("button", name="Dismiss: Model limit reached").click()
    expect(page.locator(".pa-ns-row")).to_have_count(1)
    wait_until(lambda: [i["id"] for i in chat.notices.items] == ["scope"], page)

    chat.notices.show("limit", LIMIT)
    expect(page.locator(".pa-ns-row")).to_have_count(1)
    chat.notices.show("limit", Notice(title="Model limit reached", text="Answers use another model", severity="warning"))
    expect(page.locator(".pa-ns-row")).to_have_count(2)


def test_not_dismissible_row_has_no_dismiss_button(page):
    chat = _chat(page)
    chat.notices.show("wait", Notice(title="Reconnecting"), dismissible=False)

    expect(page.locator(".pa-ns-row")).to_have_count(1)
    expect(page.locator(".pa-ns-close")).to_have_count(0)


@pytest.mark.parametrize("width", [360, 390])
def test_narrow_stack_wraps_actions_under_the_title(page, width):
    chat = _chat(page, width=width)
    chat.notices.show("scope", SCOPE, group="needs_you")

    row = page.locator(".pa-ns-row")
    expect(row.locator(".pa-ns-under .pa-ns-action").first).to_be_visible()
    expect(row.locator(".pa-ns-main .pa-ns-actions")).to_be_hidden()
    expect(row.locator(".pa-ns-desc")).to_be_hidden()
    title, action = row.locator(".pa-ns-title").bounding_box(), row.locator(".pa-ns-under .pa-ns-action").first.bounding_box()
    assert action["y"] >= title["y"] + title["height"] - 1


def test_wide_stack_keeps_one_line_per_row(page):
    chat = _chat(page, width=700)
    chat.notices.show("scope", SCOPE, group="needs_you")

    row = page.locator(".pa-ns-row")
    expect(row.locator(".pa-ns-desc")).to_be_visible()
    expect(row.locator(".pa-ns-main .pa-ns-action").first).to_be_visible()
    expect(row.locator(".pa-ns-under")).to_be_hidden()


def test_queued_question_shows_as_next_row_and_cancels(page):
    state = RunState()
    chat = AgentChat(state=state, callback=lambda text: None, add_user_message=False, queue_while_running=True)
    page.set_viewport_size({"width": 460, "height": 700})
    serve_component(page, pmui.Column(chat, width=420, height=600))
    textarea = page.locator("textarea").first
    expect(textarea).to_be_visible()
    state.running = True

    textarea.fill("plot it by region")
    textarea.press("Enter")
    row = page.locator(".pa-ns-row")
    expect(row).to_contain_text("Next: plot it by region")
    wait_until(lambda: chat.queued == "plot it by region", page)

    page.get_by_role("button", name="Dismiss: Next: plot it by region").click()
    expect(row).to_have_count(0)
    wait_until(lambda: chat.queued is None, page)


def test_closed_drawer_floats_the_chat_notices(page):
    drawer = AgentDrawer(state=RunState(), main=pmui.Typography("The app"), open=False)
    page.set_viewport_size({"width": 1000, "height": 700})
    serve_component(page, pmui.Column(pmui.Row(drawer.toggle), drawer, height=650, sizing_mode="stretch_width"))
    expect(page.get_by_text("The app")).to_be_visible()
    clicked = []
    drawer.notices.show("undo", Notice(title="Added to the dashboard", actions=(NoticeAction(label="Undo"),)), group="needs_you", on_action=clicked.append)

    floating = page.locator(".pa-ns.detached")
    expect(floating).to_be_visible()
    box = floating.bounding_box()
    assert abs(box["x"] + box["width"] / 2 - 500) <= 2
    assert 650 <= box["y"] + box["height"] <= 700
    page.get_by_role("button", name="Undo").click()
    wait_until(lambda: len(clicked) == 1, page)

    page.get_by_role("button", name="Assistant", exact=True).click()
    wait_until(lambda: drawer.open, page)
    expect(floating).to_be_hidden()
    expect(page.locator(".pa-ns.attached .pa-ns-row")).to_be_visible()
