"""Unit tests for AnswerCard, AnswerAction and formatting helpers."""

import datetime as dt
import sys

import numpy as np
import pandas as pd
import panel_material_ui as pmui
import pytest

from panel_agents import AnswerAction, AnswerCard
from panel_agents.components.answer_card import (
    COPY_ROWS,
    MAX_ROWS,
    PREVIEW_ROWS,
    UNITS,
    _preview_plan,
    _table_footer,
    format_value,
    frame_text,
    humanize,
    sql_html,
    table_html,
)


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("price_usd", "Price (USD)"),
        ("unit_price_eur", "Unit price (EUR)"),
        ("capacity_mw", "Capacity mw"),
        ("t_manu", "T manu"),
        ("yearOnline", "Year online"),
        ("share_pct", "Share (%)"),
        ("GE", "GE"),
        ("usd", "Usd"),
        ("", ""),
        ("   ", ""),
        ("___", "___"),
    ],
)
def test_humanize_column_names(name, label):
    assert humanize(name) == label


@pytest.mark.parametrize(
    ("value", "column", "text"),
    [
        (47852.0, "capacity", "47,852"),
        (17192.44, "capacity", "17,192.4"),
        (48.6123, "share", "48.61"),
        (0.012345, "ratio", "0.0123"),
        (2010, "p_year", "2010"),
        (2010, "turbines", "2,010"),
        (float("nan"), "x", "\u2013"),
        (float("inf"), "x", "\u221e"),
        (float("-inf"), "x", "-\u221e"),
        (None, "x", "\u2013"),
        (True, "x", "True"),
        (dt.datetime(2024, 1, 2), "day", "2024-01-02"),
        (dt.datetime(2024, 1, 2, 14, 30), "ts", "2024-01-02 14:30"),
        (dt.date(2024, 1, 2), "day", "2024-01-02"),
        (np.int64(2024), "p_year", "2024"),
        (np.int64(1234), "count", "1,234"),
        (np.float64(12.5), "ratio", "12.5"),
        (np.bool_(True), "flag", "True"),
        ("GE Wind", "t_manu", "GE Wind"),
    ],
)
def test_format_value(value, column, text):
    assert format_value(value, column) == text


def test_format_value_fallbacks_and_custom_objects(monkeypatch):
    class Unprintable:
        def __str__(self):
            raise RuntimeError("boom")

        def __repr__(self):
            return "<unprintable>"

    class PyDateTimeLike:
        def to_pydatetime(self):
            return dt.datetime(2024, 5, 6)

    assert format_value(Unprintable()) == "<unprintable>"
    assert format_value(PyDateTimeLike()) == "2024-05-06"

    monkeypatch.setitem(sys.modules, "numpy", None)
    assert format_value(1234, "count") == "1,234"


def test_table_html_handles_duplicate_columns_without_failing():
    frame = pd.DataFrame([[1, 2]], columns=["a", "a"])
    rendered = table_html(frame)
    assert "<td>1</td><td>2</td>" in rendered


def test_table_html_escapes_untrusted_content_and_truncates():
    frame = pd.DataFrame(
        {"<script>": ["<img src=x onerror=alert(1)>", "Vestas"], "capacity_mw": [47852.0, 3.5]}
    )
    rendered = table_html(frame, labels=lambda name: "Maker" if name == "<script>" else None)

    assert "<div>Maker</div>" in rendered
    assert '<div class="name">&lt;script&gt;</div>' in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered
    assert "<script>" not in rendered
    assert "<img" not in rendered
    assert '<td class="num">47,852</td>' in rendered
    assert "2 rows" in rendered

    long_rendered = table_html(pd.DataFrame({"x": range(120)}), max_rows=50)
    assert long_rendered.count("<tr>") == 51
    assert "50 of 120 rows" in long_rendered


def test_sql_html_escapes_and_highlights():
    rendered = sql_html("SELECT '<script>' AS x, 10 FROM sales")

    assert '<span class="kw">SELECT</span>' in rendered
    assert '<span class="str">&#x27;&lt;script&gt;&#x27;</span>' in rendered
    assert '<span class="num">10</span>' in rendered
    assert "<script>" not in rendered


def test_frame_text_delimited_export():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    assert frame_text(frame, sep=",", max_rows=2) == "a,b\n1,x\n2,y\n"
    assert frame_text(frame, sep="\t", max_rows=1) == "a\tb\n1\tx\n"


def test_answer_action_validation():
    action = AnswerAction.coerce({"id": "refine", "label": "Refine", "icon": "edit_note", "tooltip": "Refine answer"})
    assert action.to_dict() == {"id": "refine", "label": "Refine", "icon": "edit_note", "tooltip": "Refine answer"}

    with pytest.raises(ValueError, match="id"):
        AnswerAction(id="", label="Refine")
    with pytest.raises(ValueError, match="label"):
        AnswerAction(id="refine", label="")
    with pytest.raises(TypeError, match="AnswerAction or dict"):
        AnswerAction.coerce("refine")  # type: ignore[arg-type]


def test_answer_card_auto_caption_lazy_tabs_and_callable_data():
    rows = [pd.DataFrame({"region": ["EMEA", "APAC"], "revenue_usd": [100, 200]})]
    card = AnswerCard(
        object=pmui.Typography("Chart placeholder"),
        title="Revenue by region",
        kind="chart",
        kind_label="bar chart",
        sources=["sales"],
        data=lambda: rows[0],
        sql="SELECT region, SUM(revenue_usd) FROM sales GROUP BY region",
    )

    assert card.caption == "2 rows \u00b7 from sales \u00b7 bar chart"
    assert card.tabs == ["chart", "data", "sql"]
    assert card.tab == "chart"
    # Data and SQL HTML stay empty until their tabs are shown.
    assert card._data_html == ""
    assert card._sql_html == ""

    card.show_tab("data")
    assert card.tab == "data"
    assert "EMEA" in card._data_html
    assert card._sql_html == ""

    card.show_tab("sql")
    assert card.tab == "sql"
    assert '<span class="kw">SELECT</span>' in card._sql_html

    # Invalid tab is ignored.
    card.show_tab("number")
    assert card.tab == "sql"

    # Updating callable data refreshes caption and regenerates HTML when shown.
    rows[0] = pd.DataFrame({"region": ["AMER"], "revenue_usd": [300]})
    card.update_data()
    assert card.caption == "1 row \u00b7 from sales \u00b7 bar chart"
    card.show_tab("data")
    assert "AMER" in card._data_html
    assert "EMEA" not in card._data_html


def test_answer_card_explicit_caption_and_non_synced_python_params():
    frame = pd.DataFrame({"a": [1, 2]})
    card = AnswerCard(
        title="Custom",
        caption="Fixed caption",
        kind="data",
        data=frame,
        actions=[AnswerAction("refine", "Refine", icon="edit_note")],
    )
    assert card.caption == "Fixed caption"
    # Kind "data" with no object populates the table immediately.
    assert "<table" in card._data_html

    model = card.get_root()
    props = model.data.properties_with_values()
    assert "data" not in props
    assert "column_labels" not in props
    assert props["actions"] == [{"id": "refine", "label": "Refine", "icon": "edit_note"}]


def test_answer_card_messages_are_server_gated():
    frame = pd.DataFrame({"a": [1, 2]})
    card = AnswerCard(
        object=pmui.Typography("View"),
        title="Sales",
        data=frame,
        sql="SELECT 1",
        sql_action_label="Open SQL",
        builds_on="Earlier card",
        primary_action="Add to dashboard",
        primary_menu=True,
        status_label="On Overview",
        actions=[AnswerAction("refine", "Refine", icon="edit_note")],
        more_actions=[AnswerAction("comment", "Comment", icon="add_comment")],
        filename="sales_data",
    )
    events = []
    sent = []
    card.on_action(lambda kind, msg: events.append((kind, msg)))
    card._send_msg = lambda msg: sent.append(msg)  # type: ignore[method-assign]

    card._handle_msg({"type": "primary"})
    card._handle_msg({"type": "primary_menu"})
    card._handle_msg({"type": "status"})
    card._handle_msg({"type": "builds_on"})
    card._handle_msg({"type": "sql_action"})
    card._handle_msg({"type": "action", "action": "refine"})
    card._handle_msg({"type": "action", "action": "comment"})
    card._handle_msg({"type": "action", "action": "not_offered"})  # ignored
    card._handle_msg({"type": "copy"})
    card._handle_msg({"type": "download"})

    # Busy suppresses primary clicks.
    card.busy = True
    card._handle_msg({"type": "primary"})

    # Overflow menu dispatches tab, download, and custom action; ignores divider/out of bounds.
    comment_idx = next(i for i, item in enumerate(card._more_items) if isinstance(item, dict) and item.get("action") == "comment")
    sql_idx = next(i for i, item in enumerate(card._more_items) if isinstance(item, dict) and item.get("tab") == "sql")
    download_idx = next(i for i, item in enumerate(card._more_items) if isinstance(item, dict) and item.get("do") == "download")
    divider_idx = next(i for i, item in enumerate(card._more_items) if item is None)
    card._handle_msg("not-a-dict")
    card._handle_msg({"type": "more", "index": sql_idx})
    card._handle_msg({"type": "more", "index": download_idx})
    card._handle_msg({"type": "more", "index": divider_idx})
    card._handle_msg({"type": "more", "index": comment_idx})
    card._handle_msg({"type": "more", "index": 999})
    card._handle_msg({"type": "more", "index": True})

    assert card.tab == "sql"
    assert events == [
        ("primary", {"type": "primary"}),
        ("primary_menu", {"type": "primary_menu"}),
        ("status", {"type": "status"}),
        ("builds_on", {"type": "builds_on"}),
        ("sql_action", {"type": "sql_action"}),
        ("action", {"type": "action", "action": "refine"}),
        ("action", {"type": "action", "action": "comment"}),
        ("action", {"type": "action", "action": "comment"}),
    ]
    assert sent == [
        {"type": "copy", "text": "a\n1\n2\n"},
        {"type": "download", "text": "a\n1\n2\n", "filename": "sales_data.csv"},
        {"type": "download", "text": "a\n1\n2\n", "filename": "sales_data.csv"},
    ]


def test_answer_card_compact_moves_tabs_and_data_actions_into_more_menu():
    card = AnswerCard(
        object=pmui.Typography("View"),
        title="Sales",
        data=pd.DataFrame({"a": [1]}),
        sql="SELECT 1",
        compact=True,
    )
    labels = [item["label"] for item in card._more_items if isinstance(item, dict)]
    assert "Show chart" in labels
    assert "Show data" in labels
    assert "Show SQL" in labels
    assert "Copy data" in labels
    assert "Download CSV" in labels


def test_humanize_uses_registered_units(monkeypatch):
    monkeypatch.setitem(UNITS, "mw", "MW")

    assert humanize("new_capacity_mw") == "New capacity (MW)"


def test_answer_card_menu_flags_items_for_narrow_and_wide_cards():
    card = AnswerCard(
        object=pmui.Typography("View"),
        data=pd.DataFrame({"a": [1]}),
        sql="SELECT 1",
        more_actions=[AnswerAction("comment", "Comment")],
    )

    def shown(when):
        return [
            item["label"] if item else None
            for item in card._more_items
            if item is None or item.get("when") in (None, when)
        ]

    assert shown("narrow") == ["Show chart", "Show data", "Show SQL", None, "Copy data", "Download CSV", None, "Comment"]
    assert shown("wide") == [None, "Show SQL", "Download CSV", None, "Comment"]


def test_answer_card_data_callable_errors_are_logged(caplog):
    def broken():
        raise RuntimeError("database is down")

    with caplog.at_level("ERROR", logger="panel_agents.components.answer_card"):
        card = AnswerCard(title="Sales", data=broken)

    assert card._has_data is False
    assert "database is down" in caplog.text
    assert "'Sales'" in caplog.text


def test_answer_card_copy_and_download_use_the_rows_on_show():
    rows = [pd.DataFrame({"a": [1, 2]})]
    card = AnswerCard(object=pmui.Typography("View"), data=lambda: rows[0])
    sent = []
    card._send_msg = lambda msg: sent.append(msg)  # type: ignore[method-assign]

    rows[0] = pd.DataFrame({"a": [1, 2, 3]})
    card._handle_msg({"type": "copy"})
    card._handle_msg({"type": "download"})

    assert card.caption == "2 rows"
    assert [msg["text"] for msg in sent] == ["a\n1\n2\n", "a\n1\n2\n"]

    card.update_data()
    card._handle_msg({"type": "download"})
    assert card.caption == "3 rows"
    assert sent[-1]["text"] == "a\n1\n2\n3\n"


def test_answer_card_caption_and_tabs_set_later_are_kept_until_cleared():
    card = AnswerCard(object=pmui.Typography("View"), data=pd.DataFrame({"a": [1]}), sql="SELECT 1")

    card.caption = "Pinned"
    card.tabs = ["chart", "sql"]
    card.data = pd.DataFrame({"a": [1, 2]})
    assert card.caption == "Pinned"
    assert card.tabs == ["chart", "sql"]
    assert [item["tab"] for item in card._more_items if item and "tab" in item] == ["chart", "sql", "sql"]

    card.caption = ""
    card.tabs = []
    assert card.caption == "2 rows"
    assert card.tabs == ["chart", "data", "sql"]


def test_answer_card_without_data_handles_copy_download_and_tab_resets():
    card = AnswerCard(object=pmui.Typography("Note"), title="Summary", sql="SELECT 1")
    sent = []
    card._send_msg = lambda msg: sent.append(msg)  # type: ignore[method-assign]

    assert card._has_data is False
    assert card.tabs == ["chart", "sql"]

    # Copy still replies so the browser promise settles; download stays silent.
    card._handle_msg({"type": "copy"})
    card._send_download()
    assert sent == [{"type": "copy", "text": None}]

    # Switching to an unoffered tab snaps back to the first tab.
    card.tab = "data"
    assert card.tab == "chart"

    # Dropping the active tab's backing content falls back to kind.
    card.show_tab("sql")
    assert card.tab == "sql"
    card.sql = ""
    assert card.tabs == ["chart"]
    assert card.tab == "chart"

    # Updating more_actions (including None dividers) rebuilds the overflow menu.
    card.more_actions = [AnswerAction("pin", "Pin"), None, AnswerAction("delete", "Delete")]
    assert None in card._more_items
    labels = [item["label"] for item in card._more_items if isinstance(item, dict)]
    assert "Pin" in labels
    assert "Delete" in labels


@pytest.mark.parametrize(
    ("total", "preview_rows", "max_rows", "expanded", "expected_rows", "expected_can_expand", "expected_footer"),
    [
        (0, 10, 50, False, 0, False, "0 rows"),
        (1, 10, 50, False, 1, False, "1 row"),
        (10, 10, 50, False, 10, False, "10 rows"),
        (11, 10, 50, False, 11, False, "11 rows"),
        (12, 10, 50, False, 12, False, "12 rows"),
        (13, 10, 50, False, 10, True, "Showing 10 of 13 rows"),
        (13, 10, 50, True, 13, True, "13 rows"),
        (50, 10, 50, False, 10, True, "Showing 10 of 50 rows"),
        (50, 10, 50, True, 50, True, "50 rows"),
        (1234, 10, 50, False, 10, True, "Showing 10 of 1,234 rows"),
        (1234, 10, 50, True, 50, True, "Showing 50 of 1,234 rows"),
        (100, 10, 12, False, 12, False, "Showing 12 of 100 rows"),
        (100, 10, 5, False, 5, False, "Showing 5 of 100 rows"),
        (100, 50, 50, False, 50, False, "Showing 50 of 100 rows"),
    ],
)
def test_preview_plan_and_footer_text(
    total, preview_rows, max_rows, expanded, expected_rows, expected_can_expand, expected_footer
):
    rows, can_expand = _preview_plan(total, preview_rows, max_rows, expanded=expanded)
    assert rows == expected_rows
    assert can_expand is expected_can_expand
    assert _table_footer(rows, total) == expected_footer


def test_answer_card_preview_rows_expand_collapse_and_threshold():
    assert PREVIEW_ROWS == 10
    assert MAX_ROWS == 50

    # <= preview_rows + 2 shows all rows with no expand button and ignores toggle_data.
    small = AnswerCard(kind="data", data=pd.DataFrame({"x": range(12)}))
    assert small._data_html.count("<tr>") == 13
    assert small._data_footer == "12 rows"
    assert small._data_can_expand is False
    small._handle_msg({"type": "toggle_data"})
    assert small.data_expanded is False

    # 1,234 rows starts at 10, expands to 50, survives tab switches and data updates, and collapses back.
    rows = [pd.DataFrame({"x": range(1234)})]
    card = AnswerCard(
        object=pmui.Typography("Chart"),
        title="Large table",
        data=lambda: rows[0],
    )
    sent = []
    card._send_msg = lambda msg: sent.append(msg)  # type: ignore[method-assign]

    card.show_tab("data")
    assert card._data_html.count("<tr>") == 11
    assert card._data_footer == "Showing 10 of 1,234 rows"
    assert card._data_can_expand is True
    assert card.data_expanded is False

    # Copy and Download still cover COPY_ROWS and the full table while collapsed.
    card._handle_msg({"type": "copy"})
    card._handle_msg({"type": "download"})
    assert len(sent[0]["text"].splitlines()) == COPY_ROWS + 1
    assert len(sent[1]["text"].splitlines()) == 1234 + 1

    # Expand in place.
    card._handle_msg({"type": "toggle_data"})
    assert card.data_expanded is True
    assert card._data_html.count("<tr>") == 51
    assert card._data_footer == "Showing 50 of 1,234 rows"

    # Expanded state is per-card and survives tab switches and update_data().
    other = AnswerCard(kind="data", data=pd.DataFrame({"x": range(100)}))
    assert other.data_expanded is False
    assert other._data_html.count("<tr>") == 11

    card.show_tab("chart")
    card.show_tab("data")
    assert card.data_expanded is True
    assert card._data_html.count("<tr>") == 51

    rows[0] = pd.DataFrame({"x": range(2000)})
    card.update_data()
    assert card.data_expanded is True
    assert card._data_html.count("<tr>") == 51
    assert card._data_footer == "Showing 50 of 2,000 rows"

    # Collapse back.
    card._handle_msg({"type": "toggle_data"})
    assert card.data_expanded is False
    assert card._data_html.count("<tr>") == 11
    assert card._data_footer == "Showing 10 of 2,000 rows"

    # Updating preview_rows or max_rows refreshes the rendered table, clears it lazily off-tab,
    # ignores cards without data, and keeps preview_rows Python-only.
    card.preview_rows = 15
    assert card._data_html.count("<tr>") == 16
    assert card._data_footer == "Showing 15 of 2,000 rows"
    card.show_tab("chart")
    card.preview_rows = 8
    assert card._data_html == ""
    card.show_tab("data")
    assert card._data_html.count("<tr>") == 9
    card.max_rows = 20
    card.data_expanded = True
    assert card._data_html.count("<tr>") == 21
    assert card._data_footer == "Showing 20 of 2,000 rows"

    empty = AnswerCard(object=pmui.Typography("Only view"))
    empty.preview_rows = 5
    assert empty._data_html == ""

    model = card.get_root()
    props = model.data.properties_with_values()
    assert "preview_rows" not in props
    assert "max_rows" not in props


def test_table_html_optional_footer_and_default_max_rows():
    frame = pd.DataFrame({"x": range(120)})
    with_footer = table_html(frame)
    assert with_footer.count("<tr>") == MAX_ROWS + 1
    assert "Showing 50 of 120 rows" in with_footer

    without_footer = table_html(frame, max_rows=10, include_footer=False)
    assert without_footer.count("<tr>") == 11
    assert "pa-answer-table-foot" not in without_footer
