import panel as pn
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


def _lightness(css_color):
    """Mean of the RGB channels in 0-1 of an ``rgb(...)`` or ``color(srgb ...)`` computed color."""
    inner = css_color[css_color.index("(") + 1:css_color.index(")")]
    if inner.startswith("srgb"):
        return sum(float(c) for c in inner.split()[1:4]) / 3
    return sum(int(c) for c in inner.replace(",", " ").split()[:3]) / 3 / 255


def _chat(page, width=420, dark=False):
    chat = AgentChat(state=RunState())
    page.set_viewport_size({"width": width + 40, "height": 700})
    serve_component(page, pn.ui.Page(main=[pn.ui.Column(chat, width=width, height=600)], dark_theme=dark))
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


@pytest.mark.parametrize(("width", "dark"), [(420, False), (420, True), (360, False), (390, True)])
def test_stack_is_flush_with_the_input(page, width, dark):
    chat = _chat(page, width=width, dark=dark)
    chat.notices.show("approval", APPROVAL, group="needs_you")
    chat.notices.show("scope", SCOPE, group="needs_you")
    chat.notices.show("limit", LIMIT)
    stack = page.locator(".pa-ns")
    expect(page.locator(".pa-ns-more")).to_be_visible()
    composer = page.locator(".MuiInputBase-root").first

    def flush():
        box, field = stack.bounding_box(), composer.bounding_box()
        return (
            abs(box["x"] - field["x"]) <= 0.5
            and abs(box["width"] - field["width"]) <= 0.5
            and abs(box["y"] + box["height"] - field["y"]) <= 0.5
        )

    wait_until(flush, page)
    radius = composer.evaluate("e => getComputedStyle(e).borderTopLeftRadius")
    assert radius == "0px"

    chat.notices.clear("approval")
    chat.notices.clear("scope")
    chat.notices.clear("limit")
    expect(stack).to_have_count(0)
    wait_until(lambda: composer.evaluate("e => getComputedStyle(e).borderTopLeftRadius") != "0px", page)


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
    action = row.locator(".pa-ns-action").first
    expect(action).to_be_visible()
    expect(row.locator(".pa-ns-action")).to_have_count(2)
    expect(row.locator(".pa-ns-desc")).to_be_hidden()
    title, button = row.locator(".pa-ns-title").bounding_box(), action.bounding_box()
    assert button["y"] >= title["y"] + title["height"] - 1
    assert button["x"] >= title["x"] - 1


def test_wide_stack_keeps_one_line_per_row(page):
    chat = _chat(page, width=700)
    chat.notices.show("scope", SCOPE, group="needs_you")

    row = page.locator(".pa-ns-row")
    expect(row.locator(".pa-ns-desc")).to_be_visible()
    action = row.locator(".pa-ns-action").first
    expect(action).to_be_visible()
    title, button = row.locator(".pa-ns-title").bounding_box(), action.bounding_box()
    assert button["y"] < title["y"] + title["height"]


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
def test_menu_overflow_and_details_actions(page, dark):
    chat = _chat(page, width=700, dark=dark)
    clicked = []
    notice = Notice(
        title="Run failed", text="The query timed out", severity="error", details="Traceback: timeout after 30s",
        actions=(
            NoticeAction(label="Retry with", menu=("smaller model", "larger model")),
            NoticeAction(label="Why", details=True),
            NoticeAction(label="Report"),
        ),
    )
    chat.notices.show("failed", notice, group="needs_you", on_action=clicked.append)
    row = page.locator(".pa-ns-row")
    expect(row).to_have_count(1)
    assert (_lightness(row.evaluate("el => getComputedStyle(el).backgroundColor")) < 0.5) == dark

    page.get_by_role("button", name="Retry with").click()
    page.get_by_role("menuitem", name="larger model").click()
    wait_until(lambda: [(p["label"], p["item"]) for p in clicked] == [("Retry with", 1)], page)

    page.get_by_role("button", name="Why").click()
    expect(row.locator(".pa-ns-details")).to_contain_text("Traceback: timeout after 30s")
    assert len(clicked) == 1

    page.get_by_role("button", name="More actions").click()
    page.get_by_role("menuitem", name="Report").click()
    wait_until(lambda: [p["label"] for p in clicked] == ["Retry with", "Report"], page)


def test_queued_question_is_sent_when_the_run_ends(page):
    state, sent = RunState(), []
    chat = AgentChat(state=state, callback=sent.append, add_user_message=False, queue_while_running=True)
    page.set_viewport_size({"width": 460, "height": 700})
    serve_component(page, pn.ui.Column(chat, width=420, height=600))
    textarea = page.locator("textarea").first
    expect(textarea).to_be_visible()
    state.running = True

    textarea.fill("plot it by region")
    textarea.press("Enter")
    expect(page.locator(".pa-ns-row")).to_contain_text("Next: plot it by region")

    state.running = False
    wait_until(lambda: sent == ["plot it by region"], page)
    expect(page.locator(".pa-ns-row")).to_have_count(0)


def test_queued_question_shows_as_next_row_and_cancels(page):
    state = RunState()
    chat = AgentChat(state=state, callback=lambda text: None, add_user_message=False, queue_while_running=True)
    page.set_viewport_size({"width": 460, "height": 700})
    serve_component(page, pn.ui.Column(chat, width=420, height=600))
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
    drawer = AgentDrawer(state=RunState(), main=pn.ui.Typography("The app"), open=False)
    page.set_viewport_size({"width": 1000, "height": 700})
    serve_component(page, pn.ui.Column(pn.ui.Row(drawer.toggle), drawer, height=650, sizing_mode="stretch_width"))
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


def test_detached_stack_menu_opens_above_the_stack(page):
    drawer = AgentDrawer(state=RunState(), main=pn.ui.Typography("The app"), open=False)
    page.set_viewport_size({"width": 1000, "height": 700})
    serve_component(page, pn.ui.Column(pn.ui.Row(drawer.toggle), drawer, height=650, sizing_mode="stretch_width"))
    expect(page.get_by_text("The app")).to_be_visible()
    clicked = []
    notice = Notice(title="Pick a source", actions=(NoticeAction(label="Source", menu=("sales", "costs")),))
    drawer.notices.show("source", notice, group="needs_you", on_action=clicked.append)

    floating = page.locator(".pa-ns.detached")
    expect(floating).to_be_visible()
    floating.get_by_role("button", name="Source", exact=True).click()
    item = page.get_by_role("menuitem", name="costs")
    expect(item).to_be_visible()
    item.click()
    wait_until(lambda: [p["item"] for p in clicked] == [1], page)
