"""Playwright UI tests for StepList, AnswerCard and Snackbar."""

import re
import time

import pandas as pd
import panel as pn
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
def test_step_list_summary_variant_expands_fires_actions_and_renders_notices(page, theme):
    page.emulate_media(color_scheme=theme)
    toggles = []
    actions = []
    steps = StepList(
        variant="summary",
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
    serve_component(page, pn.ui.Page(main=[steps], dark_theme=(theme == "dark")))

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


@pytest.mark.parametrize(("variant", "timer"), [("summary", ".pa-step-time"), ("log", ".pa-row-time")])
def test_step_list_running_ticks_in_browser_and_shows_placeholder(page, variant, timer):
    started = time.time() - 1.2
    steps = StepList(
        variant=variant,
        summary="Working · step 1" if variant == "summary" else "",
        status="running",
        started=started,
        open=True,
        placeholder=True,
        steps=[StepItem(id="s1", label="Running query", status="running", started=started)],
    )
    serve_component(page, pn.ui.Page(main=[steps]))

    expect(page.locator(".pa-answer-placeholder")).to_be_visible()
    time_el = page.locator(timer).first
    expect(time_el).to_have_text(re.compile(r"\d"))
    expect(time_el).not_to_have_text(time_el.inner_text())
    if variant == "log":
        clock = page.locator(".pa-log-clock")
        expect(clock).to_have_text(re.compile(r"^\d+:\d\d$"))
        expect(clock).not_to_have_text(clock.inner_text(), timeout=3000)
        expect(page.locator(".pa-log-title")).to_contain_text("step 1")


def _work_log_steps():
    return [
        StepItem(id="s1", label="Read the dashboard", duration=0.004, details="read_dashboard"),
        StepItem(
            id="s2",
            label="Couldn't draw the chart",
            status="failed",
            detail="as top_states",
            duration=0.004,
            details="add_node\ncomponent: top_states_chart",
            error="Refused: unknown component 'top_states_chart'.",
            note="Retried in a later step, which succeeded.",
        ),
        *(StepItem(id=f"s{i}", label=f"Looked at table {i}", duration=0.01) for i in range(3, 7)),
        StepItem(
            id="s7",
            label="Changed top_makers",
            detail="top_n 8 → 6",
            duration=0.019,
            details="set_config top_makers",
            diff="- top_n: 8\n+ top_n: 6",
        ),
        StepItem(
            id="s8",
            label="Ran a query",
            detail="6 rows",
            duration=0.2,
            code="SELECT manufacturer FROM turbines",
            action_label="SQL on card",
        ),
    ]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_step_list_log_pins_failures_folds_rows_and_opens_details(page, theme):
    page.emulate_media(color_scheme=theme)
    actions = []
    steps = StepList(
        summary="Drew a chart, adjusted it",
        note="1 refused, retried",
        status="success",
        duration=4.9,
        steps=_work_log_steps(),
        model_label="gpt-5 · 8 model calls",
        model_calls=["gpt-5 · 1,200 in · 340 out · 1.1 s"],
        show_trace=True,
    )
    steps.on_action(lambda kind, msg: actions.append((kind, msg)))
    serve_component(page, pn.ui.Page(main=[steps], dark_theme=(theme == "dark")))

    header = page.get_by_role("button", name="Worked for 4.9 s · 8 steps · drew a chart, adjusted it, 1 refused, retried, expand")
    expect(header).to_be_visible()
    assert header.bounding_box()["height"] <= 32

    # Collapsed, only the failed step stays visible, with its reason and note.
    expect(page.locator(".pa-row")).to_have_count(1)
    expect(page.locator(".pa-log-pinned .pa-row-error")).to_have_text("Refused: unknown component 'top_states_chart'.")
    expect(page.locator(".pa-log-pinned .pa-row-note")).to_have_text("Retried in a later step, which succeeded.")

    # Opened, the earliest successful step folds away; the failed one stays.
    header.click()
    wait_until(lambda: steps.open is True, page)
    expect(page.locator(".pa-row")).to_have_count(7)
    expect(page.locator(".pa-row-label", has_text="Read the dashboard")).to_have_count(0)
    for row in page.locator(".pa-row-head").all():
        assert row.bounding_box()["height"] <= 26
    page.get_by_role("button", name="1 earlier step").click()
    expect(page.locator(".pa-row")).to_have_count(8)

    # Row details open from the keyboard and show arguments, diff and code.
    diff_row = page.get_by_role("button", name="Changed top_makers. top_n 8 → 6")
    diff_row.focus()
    page.keyboard.press("Enter")
    expect(diff_row).to_have_attribute("aria-expanded", "true")
    expect(page.locator(".pa-diff-del")).to_have_text("- top_n: 8")
    expect(page.locator(".pa-diff-add")).to_have_text("+ top_n: 6")
    page.get_by_role("button", name="Couldn't draw the chart. as top_states. failed").click()
    expect(page.locator(".pa-row-details", has_text="component: top_states_chart")).to_be_visible()
    expect(page.locator(".pa-row-box-note")).to_have_text("Retried in a later step, which succeeded.")
    page.get_by_role("button", name="Ran a query. 6 rows").click()
    expect(page.locator(".pa-row-code")).to_have_text("SELECT manufacturer FROM turbines")
    page.get_by_role("button", name="SQL on card").click()

    page.get_by_role("button", name="Show model calls").click()
    expect(page.locator(".pa-model-call-list")).to_contain_text("1,200 in")
    page.get_by_role("button", name="Open trace").click()

    wait_until(lambda: len(actions) == 2, page)
    assert actions == [("step_action", {"type": "step_action", "step": "s8"}), ("trace", {"type": "trace"})]


@pytest.mark.parametrize("width", [360, 390])
def test_step_list_log_header_stays_on_one_line_when_narrow(page, width):
    page.set_viewport_size({"width": width, "height": 800})
    steps = StepList(
        summary="Looked at the tables, read three columns of turbines, drew a chart and ran one query",
        note="1 refused, retried",
        status="success",
        duration=12.3,
        steps=_work_log_steps(),
    )
    serve_component(page, pn.ui.Page(main=[steps]))

    header = page.locator(".pa-log-head")
    expect(header).to_be_visible()
    box = header.bounding_box()
    assert box["height"] <= 32
    assert box["x"] + box["width"] <= width
    note = page.locator(".pa-log-note").bounding_box()
    assert note["x"] + note["width"] <= width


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
        object=pn.ui.Typography("Chart view body", css_classes=["test-chart-body"]),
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
        footer_view=pn.ui.Typography("Rated", css_classes=["test-footer-slot"]),
    )
    card.on_action(lambda kind, msg: actions.append((kind, msg)))
    serve_component(page, pn.ui.Page(main=[card], dark_theme=(theme == "dark")))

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
        object=pn.ui.Typography("Chart body", css_classes=["test-chart-body"]),
        title="Revenue",
        data=pd.DataFrame({"region": ["EMEA"], "revenue_usd": [100]}),
        sql="SELECT region FROM sales",
    )
    serve_component(page, pn.ui.Page(main=[card]))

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
    trigger = pn.ui.Button(
        label="Notify",
        on_click=lambda _: bar.show("Added to Overview", actions=[("Undo", lambda: clicked.append("undo"))]),
    )
    serve_component(page, pn.ui.Page(main=[trigger, bar]))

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
        object=pn.ui.Typography("Compact chart", css_classes=["compact-chart"]),
        title="Compact answer",
        kind="chart",
        data=pd.DataFrame({"region": ["EMEA"], "sales": [42]}),
        sql="SELECT * FROM sales",
        compact=True,
    )
    serve_component(page, pn.ui.Page(main=[card]))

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
        object=pn.ui.Typography("Chart view", css_classes=["preview-chart-body"]),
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
    serve_component(page, pn.ui.Page(main=[large, second, small], dark_theme=(theme == "dark")))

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
    serve_component(page, pn.ui.Page(main=[card]))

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


@pytest.mark.parametrize("variant", ["summary", "log"])
def test_step_list_running_icons_stay_icon_sized(page, variant):
    page.set_viewport_size({"width": 360, "height": 800})
    started = time.time()
    steps = StepList(
        variant=variant,
        summary="Working · step 1",
        status="running",
        started=started,
        open=True,
        steps=[StepItem(id="s1", label="Running query", status="running", started=started)],
    )
    serve_component(page, pn.ui.Page(main=[steps]))

    spinners = page.locator(".pa-spinner")
    expect(spinners).to_have_count(2)
    for spinner in spinners.all():
        box = spinner.bounding_box()
        assert box["width"] <= 24
        assert box["height"] <= 24
    header = page.get_by_role("button", name=re.compile(r"^Working"))
    box = header.bounding_box()
    assert box["x"] + box["width"] <= 360


def test_step_list_log_pins_denials_and_shows_notes_without_an_error(page):
    steps = StepList(
        status="stopped",
        steps=[
            StepItem(id="s1", label="Read the dashboard", duration=0.1),
            StepItem(id="s2", label="Delete the chart", status="denied", approval="Denied by ada"),
            StepItem(id="s3", label="Drew a chart", note="Retried in a later step, which succeeded."),
        ],
    )
    serve_component(page, pn.ui.Page(main=[steps]))

    header = page.locator(".pa-log-head")
    expect(header.locator(".pa-log-lead")).to_have_text("Stopped")
    expect(header).to_contain_text("Stopped · 3 steps")
    expect(page.locator(".pa-log-pinned .pa-row-error")).to_have_text("Denied by ada")

    header.click()
    wait_until(lambda: steps.open is True, page)
    note_row = page.get_by_role("button", name="Drew a chart")
    expect(note_row).to_have_attribute("aria-expanded", "false")
    expect(page.locator(".pa-log-rows .pa-row-note")).to_have_text("Retried in a later step, which succeeded.")
    note_row.click()
    expect(page.locator(".pa-row-box-note")).to_have_text("Retried in a later step, which succeeded.")
    page.get_by_role("button", name="Delete the chart. denied").click()
    expect(page.locator(".pa-row-approval.denied")).to_have_text("Denied by ada")


def test_step_list_log_header_without_duration_leads_with_the_count(page):
    steps = StepList(steps=[StepItem(id="s1", label="Read"), StepItem(id="s2", label="Wrote")])
    serve_component(page, pn.ui.Page(main=[steps]))

    expect(page.locator(".pa-log-lead")).to_have_text("2 steps")


def test_step_list_log_refolds_and_drops_the_fold_button_when_steps_shrink(page):
    steps = StepList(open=True, steps=_work_log_steps())
    serve_component(page, pn.ui.Page(main=[steps]))

    page.get_by_role("button", name="1 earlier step").click()
    expect(page.locator(".pa-row")).to_have_count(8)
    page.get_by_role("button", name="Hide earlier steps").click()
    expect(page.locator(".pa-row")).to_have_count(7)

    page.get_by_role("button", name="1 earlier step").click()
    steps.steps = _work_log_steps()[:3]
    expect(page.locator(".pa-row")).to_have_count(3)
    expect(page.locator(".pa-log-fold")).to_have_count(0)

    steps.steps = _work_log_steps()
    steps.max_rows = 0
    expect(page.locator(".pa-row")).to_have_count(8)
    expect(page.locator(".pa-log-fold")).to_have_count(0)


def test_step_list_log_copies_code_separately_from_details(page):
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    steps = StepList(
        open=True,
        steps=[
            StepItem(
                id="s1",
                label="Ran a query",
                details="run_sql\ntable: turbines",
                code="SELECT 1",
                code_label="Copy SQL",
            )
        ],
    )
    serve_component(page, pn.ui.Page(main=[steps]))

    page.get_by_role("button", name="Ran a query").click()
    page.get_by_role("button", name="Copy SQL").click()
    # Chromium on Windows reads clipboard text back with CRLF line endings.
    clipboard = lambda: page.evaluate("navigator.clipboard.readText()").replace("\r\n", "\n")
    wait_until(lambda: clipboard() == "SELECT 1", page)
    page.get_by_role("button", name="Copy details").click()
    wait_until(lambda: clipboard() == "run_sql\ntable: turbines", page)


@pytest.mark.parametrize("width", [360, 390])
def test_step_list_log_opened_rows_and_footer_fit_narrow_widths(page, width):
    page.set_viewport_size({"width": width, "height": 900})
    steps = StepList(
        open=True,
        duration=4.9,
        steps=_work_log_steps(),
        model_label="gpt-5 · 8 model calls",
        model_calls=["gpt-5 · 1,200 in · 340 out · 1.1 s"],
        show_trace=True,
    )
    serve_component(page, pn.ui.Page(main=[steps]))

    for name in ["Changed top_makers. top_n 8 → 6", "Ran a query. 6 rows"]:
        page.get_by_role("button", name=name).click()
    expect(page.locator(".pa-row-body")).to_have_count(2)
    for el in page.locator(".pa-row-head, .pa-row-body, .pa-log-foot").all():
        box = el.bounding_box()
        assert box["x"] + box["width"] <= width
    row_x = page.locator(".pa-row-head").first.bounding_box()["x"]
    foot_x = page.locator(".pa-log-foot").bounding_box()["x"]
    assert abs(foot_x - row_x) <= 4
