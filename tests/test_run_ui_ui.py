"""Playwright UI tests for StepList, AnswerCard and Snackbar."""

import time

import pandas as pd
import panel_material_ui as pmui
import pytest

pytest.importorskip("playwright")

from panel.io.state import state as pn_state
from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect

from panel_agents import (
    AnswerAction,
    AnswerCard,
    Notice,
    NoticeAction,
    Snackbar,
    StepItem,
    StepList,
)

pytestmark = pytest.mark.ui


@pytest.fixture(autouse=True)
def cleanup_servers():
    try:
        yield
    finally:
        pn_state.reset()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_step_list_expands_fires_actions_and_renders_notices(page, theme):
    page.emulate_media(color_scheme=theme)
    toggles = []
    actions = []
    steps = StepList(
        summary="Looked at sales · drew a chart",
        note="1 failed and was fixed",
        status="success",
        duration=2.4,
        open=False,
        steps=[
            StepItem(
                id="s1",
                label="Ran a query",
                status="success",
                detail="sales: 12 rows",
                duration=0.45,
                code="SELECT region, SUM(amount) FROM sales GROUP BY region",
                action_label="SQL on card",
            ),
            StepItem(
                id="s2",
                label="Checked permissions",
                status="denied",
                error="Access denied",
                approval="Denied by ada",
                duration=0.1,
            ),
        ],
        model_label="gpt-5 · 2 model calls",
        model_calls=["gpt-5 · 1,200 in · 340 out · 1.1 s", "gpt-5 · 1,500 in · 120 out · 0.8 s"],
        show_trace=True,
        notices=[
            Notice(
                severity="warning",
                title="Scope notice",
                text="Filtered to active region.",
                details="region=EMEA",
                key="n1",
                actions=(
                    NoticeAction("Expand scope", variant="contained"),
                    NoticeAction("Switch model", menu=("Model A", "Model B")),
                    NoticeAction("Show details", variant="text", details=True),
                ),
            )
        ],
    )
    steps.on_toggle(lambda opened: toggles.append(opened))
    steps.on_action(lambda kind, msg: actions.append((kind, msg)))
    serve_component(page, pmui.Page(main=[steps], dark_theme=(theme == "dark")))

    summary_btn = page.get_by_role("button", name="Looked at sales · drew a chart · 2.4 s, 1 failed and was fixed, expand")
    expect(summary_btn).to_be_visible()
    expect(page.locator(".pa-step")).to_have_count(0)

    # Expand in browser.
    summary_btn.click()
    expect(page.locator(".pa-step")).to_have_count(2)
    expect(page.locator(".pa-step-label", has_text="Ran a query")).to_be_visible()
    expect(page.locator(".pa-step-code pre")).to_contain_text("SELECT region")
    expect(page.locator(".pa-step-approval", has_text="Denied by ada")).to_be_visible()
    wait_until(lambda: toggles == [True] and steps.open is True, page)

    # Toggle model calls purely in browser.
    page.get_by_role("button", name="Show model calls").click()
    expect(page.locator(".pa-model-call-list")).to_contain_text("1,200 in")
    page.get_by_role("button", name="Hide model calls").click()
    expect(page.locator(".pa-model-call-list")).to_have_count(0)

    # Step link and trace actions reach Python.
    page.get_by_role("button", name="SQL on card").click()
    page.get_by_role("button", name="Open trace").click()

    # Notice details toggles in browser; notice button and menu reach Python.
    page.get_by_role("button", name="Show details").click()
    expect(page.locator(".pa-notice-details-text")).to_have_text("region=EMEA")
    page.get_by_role("button", name="Expand scope").click()
    page.get_by_role("button", name="Switch model").click()
    page.get_by_role("menuitem", name="Model B").click()

    wait_until(lambda: len(actions) == 4, page)
    assert actions == [
        ("step_action", {"type": "step_action", "step": "s1"}),
        ("trace", {"type": "trace"}),
        ("notice", {"type": "notice", "notice": 0, "action": 0, "item": None, "key": "n1"}),
        ("notice", {"type": "notice", "notice": 0, "action": 1, "item": 1, "key": "n1"}),
    ]


def test_step_list_running_ticks_in_browser_and_shows_placeholder(page):
    started = time.time() - 1.2
    steps = StepList(
        summary="Working · step 1",
        status="running",
        started=started,
        open=True,
        placeholder=True,
        steps=[StepItem(id="s1", label="Running query", status="running", started=started)],
    )
    serve_component(page, pmui.Page(main=[steps]))

    expect(page.locator(".pa-answer-placeholder")).to_be_visible()
    time_el = page.locator(".pa-step-time").first
    expect(time_el).to_be_visible()
    first = time_el.inner_text()
    page.wait_for_timeout(350)
    second = time_el.inner_text()
    assert first != second


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_answer_card_tabs_actions_and_xss_safety(page, theme):
    page.emulate_media(color_scheme=theme)
    actions = []
    frame = pd.DataFrame(
        {
            "region": ["EMEA", "<img src=x onerror=window.__xss=1>"],
            "revenue_usd": [12500.5, 8300.0],
        }
    )
    card = AnswerCard(
        object=pmui.Typography("Chart view body", css_classes=["test-chart-body"]),
        title="Revenue <script>window.__xss=2</script>",
        kind="chart",
        kind_label="bar chart",
        sources=["sales"],
        data=frame,
        sql="SELECT '<img src=x onerror=window.__xss=3>' AS region, revenue_usd FROM sales",
        sql_meta="Ran at 14:30 on sales",
        sql_action_label="Open in SQL editor",
        builds_on="Previous revenue",
        primary_action="Add to dashboard",
        primary_menu=True,
        status_label="On Overview",
        actions=[AnswerAction("refine", "Refine", icon="edit_note")],
        more_actions=[AnswerAction("comment", "Comment", icon="add_comment")],
        footer_view=pmui.Typography("Rated", css_classes=["test-footer-slot"]),
    )
    card.on_action(lambda kind, msg: actions.append((kind, msg)))
    serve_component(page, pmui.Page(main=[card], dark_theme=(theme == "dark")))

    expect(page.locator(".pa-answer-card-title")).to_contain_text("Revenue <script>")
    expect(page.locator(".pa-answer-card-caption")).to_have_text("2 rows · from sales · bar chart")
    expect(page.locator(".test-chart-body")).to_be_visible()
    expect(page.locator(".test-footer-slot")).to_be_visible()

    # Switch to Data tab and confirm escaped values render safely.
    page.get_by_role("button", name="Data", exact=True).click()
    expect(page.locator(".pa-answer-table")).to_be_visible()
    expect(page.locator(".pa-answer-table")).to_contain_text("12,500.5")
    expect(page.locator(".pa-answer-table")).to_contain_text("<img src=x onerror=window.__xss=1>")

    # Switch to SQL tab and trigger SQL action.
    page.get_by_role("button", name="SQL", exact=True).click()
    expect(page.locator("pre.pa-sql")).to_contain_text("SELECT")
    expect(page.locator(".pa-answer-card-sql-meta")).to_have_text("Ran at 14:30 on sales")
    page.get_by_role("button", name="Open in SQL editor").click()

    # Footer actions.
    page.get_by_role("button", name="Add to dashboard").click()
    page.get_by_role("button", name="More options").click()
    page.locator(".pa-answer-card-status").click()
    page.locator(".pa-answer-card-builds-on").click()
    page.get_by_role("button", name="Refine").click()
    page.locator(".pa-answer-card-more").click()
    page.get_by_role("menuitem", name="Comment").click()

    wait_until(lambda: len(actions) == 7, page)
    assert actions == [
        ("sql_action", {"type": "sql_action"}),
        ("primary", {"type": "primary"}),
        ("primary_menu", {"type": "primary_menu"}),
        ("status", {"type": "status"}),
        ("builds_on", {"type": "builds_on"}),
        ("action", {"type": "action", "action": "refine"}),
        ("action", {"type": "action", "action": "comment"}),
    ]
    assert page.evaluate("window.__xss || null") is None


def test_answer_card_on_a_phone_reaches_every_tab_from_the_menu(page):
    page.set_viewport_size({"width": 390, "height": 800})
    card = AnswerCard(
        object=pmui.Typography("Chart body", css_classes=["test-chart-body"]),
        title="Revenue",
        data=pd.DataFrame({"region": ["EMEA"], "revenue_usd": [100]}),
        sql="SELECT region FROM sales",
    )
    serve_component(page, pmui.Page(main=[card]))

    expect(page.locator(".test-chart-body")).to_be_visible()
    expect(page.locator(".pa-answer-card-tabs")).to_have_count(0)
    expect(page.locator(".pa-answer-card-copy")).to_have_count(0)

    more = page.locator(".pa-answer-card-more")
    labels = page.get_by_role("menuitem").locator(".MuiListItemText-root")
    more.click()
    expect(labels).to_have_text(["Show chart", "Show data", "Show SQL", "Copy data", "Download CSV"])
    page.get_by_role("menuitem", name="Show SQL").click()
    expect(page.locator("pre.pa-sql")).to_contain_text("SELECT")

    more.click()
    page.get_by_role("menuitem", name="Show data").click()
    expect(page.locator(".pa-answer-table")).to_contain_text("EMEA")

    more.click()
    page.get_by_role("menuitem", name="Show chart").click()
    expect(page.locator(".test-chart-body")).to_be_visible()
    wait_until(lambda: card.tab == "chart", page)

    page.set_viewport_size({"width": 1000, "height": 800})
    expect(page.locator(".pa-answer-card-tabs")).to_be_visible()
    more.click()
    expect(labels).to_have_text(["Show SQL", "Download CSV"])


def test_snackbar_shows_runs_action_and_dismisses(page):
    clicked = []
    bar = Snackbar(duration=0)
    trigger = pmui.Button(
        label="Notify",
        on_click=lambda _: bar.show("Added to Overview", actions=[("Undo", lambda: clicked.append("undo"))]),
    )
    serve_component(page, pmui.Page(main=[trigger, bar]))

    expect(page.locator(".pa-snackbar")).to_be_hidden()

    page.get_by_role("button", name="Notify").click()
    expect(page.locator(".pa-snackbar")).to_be_visible()
    expect(page.locator(".pa-snackbar-text")).to_have_text("Added to Overview")

    page.get_by_role("button", name="Undo").click()
    wait_until(lambda: clicked == ["undo"], page)
    expect(page.locator(".pa-snackbar")).to_be_hidden()

    # Re-open and dismiss with the close icon.
    page.get_by_role("button", name="Notify").click()
    expect(page.locator(".pa-snackbar")).to_be_visible()
    page.locator(".pa-snackbar-close button").click()
    expect(page.locator(".pa-snackbar")).to_be_hidden()


def test_answer_card_compact_switches_tabs_via_overflow_menu(page):
    card = AnswerCard(
        object=pmui.Typography("Compact chart", css_classes=["compact-chart"]),
        title="Compact answer",
        kind="chart",
        data=pd.DataFrame({"region": ["EMEA"], "sales": [42]}),
        sql="SELECT * FROM sales",
        compact=True,
    )
    serve_component(page, pmui.Page(main=[card]))

    expect(page.locator(".pa-answer-card-tabs")).to_have_count(0)
    expect(page.locator(".compact-chart")).to_be_visible()

    page.locator(".pa-answer-card-more").click()
    page.get_by_role("menuitem", name="Show data").click()
    expect(page.locator(".pa-answer-table")).to_contain_text("EMEA")

    page.locator(".pa-answer-card-more").click()
    page.get_by_role("menuitem", name="Show SQL").click()
    expect(page.locator("pre.pa-sql")).to_contain_text("SELECT")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_answer_card_data_preview_expands_survives_rerender_and_collapses(page, theme):
    page.emulate_media(color_scheme=theme)
    large = AnswerCard(
        object=pmui.Typography("Chart view", css_classes=["preview-chart-body"]),
        title="Sales breakdown",
        kind="chart",
        data=pd.DataFrame({"rank": range(1, 1235), "amount": [i * 10 for i in range(1, 1235)]}),
        css_classes=["pa-answer-card", "card-large"],
    )
    second = AnswerCard(
        kind="data",
        title="Second card",
        data=pd.DataFrame({"rank": range(1, 40)}),
        css_classes=["pa-answer-card", "card-second"],
    )
    small = AnswerCard(
        kind="data",
        title="Twelve rows",
        data=pd.DataFrame({"rank": range(1, 13)}),
        css_classes=["pa-answer-card", "card-small"],
    )
    serve_component(page, pmui.Page(main=[large, second, small], dark_theme=(theme == "dark")))

    # Small card (<= preview_rows + 2) shows all 12 rows without a Show more button.
    small_el = page.locator(".card-small")
    expect(small_el.locator(".pa-answer-table tbody tr")).to_have_count(12)
    expect(small_el.locator(".pa-answer-table-foot-text")).to_have_text("12 rows")
    expect(small_el.locator(".pa-answer-table-toggle")).to_have_count(0)

    # Large card opens Data tab at 10 rows with footer and Show more button.
    large_el = page.locator(".card-large")
    large_el.get_by_role("button", name="Data", exact=True).click()
    expect(large_el.locator(".pa-answer-table tbody tr")).to_have_count(10)
    expect(large_el.locator(".pa-answer-table-foot-text")).to_have_text("Showing 10 of 1,234 rows")
    toggle = large_el.locator(".pa-answer-table-toggle")
    expect(toggle).to_have_text("Show more")

    # Expanding in place reveals up to max_rows (50) and leaves sibling cards collapsed.
    toggle.click()
    expect(large_el.locator(".pa-answer-table tbody tr")).to_have_count(50)
    expect(large_el.locator(".pa-answer-table-foot-text")).to_have_text("Showing 50 of 1,234 rows")
    expect(toggle).to_have_text("Show less")
    expect(page.locator(".card-second .pa-answer-table tbody tr")).to_have_count(10)
    expect(page.locator(".card-second .pa-answer-table-toggle")).to_have_text("Show more")

    # Expanded state survives switching tabs.
    large_el.get_by_role("button", name="Chart", exact=True).click()
    expect(large_el.locator(".preview-chart-body")).to_be_visible()
    large_el.get_by_role("button", name="Data", exact=True).click()
    expect(large_el.locator(".pa-answer-table tbody tr")).to_have_count(50)
    expect(toggle).to_have_text("Show less")

    # Collapsing returns to 10 rows.
    toggle.click()
    expect(large_el.locator(".pa-answer-table tbody tr")).to_have_count(10)
    expect(large_el.locator(".pa-answer-table-foot-text")).to_have_text("Showing 10 of 1,234 rows")
    expect(toggle).to_have_text("Show more")


def test_answer_card_expanded_preview_paints_every_row_without_a_blank_band(page):
    page.set_viewport_size({"width": 800, "height": 800})
    card = AnswerCard(
        kind="data",
        title="Revenue by region and product",
        data=pd.DataFrame({"rank": range(1, 1235), "revenue": [12_500.5 - i for i in range(1234)]}),
        css_classes=["pa-answer-card", "card-expand"],
    )
    serve_component(page, pmui.Page(main=[card]))

    card_el = page.locator(".card-expand")
    rows = card_el.locator(".pa-answer-table tbody tr")
    expect(rows).to_have_count(10)
    card_el.locator(".pa-answer-table-toggle").click()
    expect(rows).to_have_count(50)

    for i in range(50):
        row = rows.nth(i)
        row.scroll_into_view_if_needed()
        expect(row).to_be_visible()
        expect(row.locator("td").first).to_have_text(str(i + 1))

    def gap_below_content():
        return card_el.locator(".pa-answer-card-inner").evaluate(
            """inner => {
                const box = inner.getBoundingClientRect()
                const last = inner.lastElementChild.getBoundingClientRect()
                return box.bottom - last.bottom
            }"""
        )

    wait_until(lambda: abs(gap_below_content()) <= 2, page)
    card_box = card_el.bounding_box()
    inner_box = card_el.locator(".pa-answer-card-inner").bounding_box()
    assert abs(card_box["height"] - inner_box["height"]) <= 2

    card_el.locator(".pa-answer-table-toggle").click()
    expect(rows).to_have_count(10)
    expect(card_el.locator(".pa-answer-table-foot-text")).to_have_text("Showing 10 of 1,234 rows")
    wait_until(lambda: abs(gap_below_content()) <= 2, page)
