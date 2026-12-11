"""A structured answer card with view, data and SQL tabs, plus actions as events.

:class:`AnswerCard` wraps any Panel viewable (chart, KPI, text, layout) in a
single compiled Material UI chrome with a header (icon, title, caption,
optional follow-up link and tab switcher), lazy-populated Data and SQL
inspection tabs, clipboard copy and CSV download, and footer actions reported
back to Python via :meth:`AnswerCard.on_action`.
"""

from __future__ import annotations

import datetime as dt
import html
import logging
import math
import re
import typing as t
from collections.abc import Callable
from dataclasses import dataclass

import param
from panel.custom import Child

from ._compiled import DIST_PATH, CompiledComponent

#: Tab metadata by key: ``(label, material_icon)``.
ANSWER_TABS = {
    "chart": ("Chart", "bar_chart"),
    "number": ("Number", "pin"),
    "data": ("Data", "table_rows"),
    "text": ("Answer", "article"),
    "code": ("Code", "code"),
    "sql": ("SQL", "code"),
}

#: Default initial rows shown in the Data tab before expanding.
PREVIEW_ROWS = 10

#: Extra rows absorbed into the preview so "Show more" never appears for 1-2 hidden rows.
_PREVIEW_SLOP = 2

#: Default maximum rows shown in the Data tab; downloads include all rows.
MAX_ROWS = 50

#: Default maximum rows placed on the clipboard by Copy.
COPY_ROWS = 1000

#: Column name suffixes :func:`humanize` turns into a parenthesized unit, by
#: lowercase suffix. Add entries for domain units, e.g. ``UNITS["mw"] = "MW"``.
UNITS = {
    "pct": "%",
    "percent": "%",
    "usd": "USD",
    "eur": "EUR",
    "km": "km",
    "kg": "kg",
}

logger = logging.getLogger(__name__)

_CARD_CSS = """
.pa-answer-card-inner {
  display: flex; flex-direction: column; width: 100%; min-width: 0;
  border: 1px solid var(--mui-palette-divider);
  border-radius: var(--mui-shape-borderRadius, 8px);
  background: var(--mui-palette-background-paper);
  overflow: hidden;
}
.pa-answer-card-header {
  display: flex; align-items: flex-start; gap: 8px; padding: 12px 16px 8px 16px; min-width: 0;
}
.pa-answer-card-heading { display: flex; flex-direction: column; flex: 1 1 auto; min-width: 0; }
.pa-answer-card-body { display: flex; flex-direction: column; min-width: 0; }
.pa-answer-card-footer {
  display: flex; align-items: center; gap: 4px; padding: 8px 12px;
  border-top: 1px solid var(--mui-palette-divider);
}
.pa-answer-card-primary-group { display: inline-flex; }
.pa-answer-card-overlays { display: inline-block; width: 0; height: 0; overflow: visible; }
"""

_TABLE_CSS = """
table.pa-answer-table { border-collapse: collapse; width: 100%; font-size: 0.875rem; }
.pa-answer-table th, .pa-answer-table td {
  padding: 8px 12px; border-bottom: 1px solid var(--mui-palette-divider); text-align: left;
  color: var(--mui-palette-text-primary); white-space: nowrap;
}
.pa-answer-table th { font-weight: 500; vertical-align: bottom; }
.pa-answer-table th .name {
  font-family: monospace; font-weight: 400; font-size: 0.75rem; color: var(--mui-palette-text-secondary);
}
.pa-answer-table .num { text-align: right; font-variant-numeric: tabular-nums; }
.pa-answer-table-wrap { overflow-x: auto; }
.pa-answer-table-foot {
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  padding: 8px 12px 4px; font-size: 0.75rem; color: var(--mui-palette-text-secondary);
}
"""

_SQL_CSS = """
pre.pa-sql {
  margin: 0; padding: 12px 16px; border-radius: var(--mui-shape-borderRadius, 8px);
  background: var(--mui-palette-action-hover); color: var(--mui-palette-text-primary);
  font-size: 0.8125rem; line-height: 1.6; overflow-x: auto;
}
pre.pa-sql .kw { color: var(--mui-palette-secondary-main); font-weight: 500; }
pre.pa-sql .num { color: var(--mui-palette-error-main); }
pre.pa-sql .str { color: var(--mui-palette-success-main); }
"""

_SQL_KEYWORDS = (
    "select|from|where|group|by|order|having|limit|offset|join|left|right|inner|outer|full|on|as|"
    "and|or|not|in|is|null|case|when|then|else|end|with|union|all|distinct|asc|desc|count|sum|avg|"
    "min|max|cast|between|like"
)


def _safe_str(value: t.Any) -> str:
    try:
        return str(value)
    except Exception:
        return repr(value)


def _is_frame(value: t.Any) -> bool:
    return hasattr(value, "columns") and hasattr(value, "itertuples") and hasattr(value, "head")


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'s' if n != 1 else ''}"


def humanize(name: t.Any) -> str:
    """Return a column name in readable words: ``price_usd`` -> ``"Price (USD)"``.

    A trailing word found in :data:`UNITS` becomes a parenthesized unit.
    """
    text = _safe_str(name).strip()
    if not text:
        return text
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    words = [w for w in re.split(r"[_\s.\-]+", spaced) if w]
    if not words:
        return text
    unit = UNITS.get(words[-1].lower()) if len(words) > 1 else None
    if unit is not None:
        words = words[:-1]
    phrase = " ".join(w if w.isupper() and len(w) > 1 else w.lower() for w in words)
    phrase = phrase[:1].upper() + phrase[1:]
    return f"{phrase} ({unit})" if unit else phrase


def _is_year(column: str, value: float) -> bool:
    return "year" in column.lower() and 1000 <= value <= 3000


def format_value(value: t.Any, column: str = "") -> str:
    """Format a scalar cell value for humans: grouped numbers, ungrouped years, ISO dates."""
    if value is None:
        return "\u2013"
    if isinstance(value, bool):
        return str(value)
    try:
        import numpy as np

        if isinstance(value, np.generic):
            value = value.item()
    except ImportError:
        pass
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value) if _is_year(column, value) else f"{value:,}"
    if isinstance(value, float):
        if math.isnan(value):
            return "\u2013"
        if math.isinf(value):
            return "\u221e" if value > 0 else "-\u221e"
        if value.is_integer() and abs(value) < 1e15:
            return format_value(int(value), column)
        magnitude = abs(value)
        text = (
            f"{value:,.1f}"
            if magnitude >= 100
            else f"{value:,.2f}"
            if magnitude >= 1
            else f"{value:.3g}"
        )
        if "." in text and "e" not in text:
            text = text.rstrip("0").rstrip(".")
        return text
    if isinstance(value, dt.datetime):
        if (value.hour, value.minute, value.second, value.microsecond) == (0, 0, 0, 0):
            return value.date().isoformat()
        return value.isoformat(sep=" ", timespec="minutes")
    if isinstance(value, dt.date):
        return value.isoformat()
    if hasattr(value, "to_pydatetime"):
        return format_value(value.to_pydatetime(), column)
    return _safe_str(value)


def _numeric(frame: t.Any, column: t.Any) -> bool:
    try:
        kind = frame[column].dtype.kind
    except Exception:
        return False
    return kind in "iuf" and not (kind in "iu" and "year" in str(column).lower())


def _table_footer(shown: int, total: int) -> str:
    if total > shown:
        return f"Showing {shown:,} of {total:,} rows"
    return _count(total, "row")


def _preview_plan(
    total: int,
    preview_rows: int = PREVIEW_ROWS,
    max_rows: int = MAX_ROWS,
    *,
    expanded: bool = False,
) -> tuple[int, bool]:
    """Return ``(rows_to_show, can_expand)`` for a table of *total* rows."""
    cap = min(total, max_rows)
    can_expand = cap > preview_rows + _PREVIEW_SLOP
    if not can_expand or expanded:
        return cap, can_expand
    return min(preview_rows, cap), True


def table_html(
    frame: t.Any,
    labels: Callable[[str], str | None] | None = None,
    max_rows: int = MAX_ROWS,
    *,
    include_footer: bool = True,
) -> str:
    """Render *frame* as an escaped HTML table with humanized headers and formatted values."""
    columns = [str(c) for c in frame.columns]
    numeric = [_numeric(frame, c) for c in frame.columns]
    head = []
    for name, is_num in zip(columns, numeric, strict=True):
        label = (labels(name) if labels is not None else None) or humanize(name)
        cls = ' class="num"' if is_num else ""
        under = (
            f'<div class="name">{html.escape(name)}</div>'
            if label.casefold() != name.casefold()
            else ""
        )
        head.append(f"<th{cls}><div>{html.escape(label)}</div>{under}</th>")
    rows = []
    shown = frame.head(max_rows)
    for record in shown.itertuples(index=False, name=None):
        cells = []
        for value, name, is_num in zip(record, columns, numeric, strict=True):
            cls = ' class="num"' if is_num else ""
            cells.append(f"<td{cls}>{html.escape(format_value(value, name))}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    table = (
        f'<div class="pa-answer-table-wrap"><table class="pa-answer-table"><thead><tr>{"".join(head)}'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )
    if not include_footer:
        return table
    foot = _table_footer(len(shown), len(frame))
    return f'{table}<div class="pa-answer-table-foot">{html.escape(foot)}</div>'


def frame_text(frame: t.Any, sep: str = "\t", max_rows: int | None = None) -> str:
    """Return *frame*, or its first *max_rows* rows, as delimited text with a header."""
    if max_rows is not None:
        frame = frame.head(max_rows)
    return frame.to_csv(index=False, sep=sep, lineterminator="\n")


def sql_html(sql: str) -> str:
    """Return *sql* as an escaped ``<pre>`` block with keyword, number and string spans."""
    pattern = re.compile(
        rf"('(?:[^']|'')*')|\b({_SQL_KEYWORDS})\b|\b(\d+(?:\.\d+)?)\b",
        re.IGNORECASE,
    )
    out, last = [], 0
    for match in pattern.finditer(sql):
        out.append(html.escape(sql[last : match.start()]))
        cls = "str" if match.group(1) else "kw" if match.group(2) else "num"
        out.append(f'<span class="{cls}">{html.escape(match.group(0))}</span>')
        last = match.end()
    out.append(html.escape(sql[last:]))
    return '<pre class="pa-sql"><code>' + "".join(out) + "</code></pre>"


@dataclass(frozen=True)
class AnswerAction:
    """An action offered in an :class:`AnswerCard`'s footer or overflow menu.

    Attributes
    ----------
    id
        Identifier sent back in ``{"type": "action", "action": id}``.
    label
        Button or menu item label.
    icon
        Optional Material icon name.
    tooltip
        Optional tooltip shown when the button renders icon-only in compact mode.
    """

    id: str
    label: str
    icon: str = ""
    tooltip: str = ""

    def __post_init__(self):
        if not self.id:
            raise ValueError("AnswerAction.id must be a non-empty string.")
        if not self.label:
            raise ValueError("AnswerAction.label must be a non-empty string.")

    @classmethod
    def coerce(cls, spec: AnswerAction | t.Mapping[str, t.Any]) -> AnswerAction:
        """Build an :class:`AnswerAction` from an existing one or a dict."""
        if isinstance(spec, AnswerAction):
            return spec
        if not isinstance(spec, t.Mapping):
            raise TypeError(f"An answer action must be an AnswerAction or dict, not {type(spec).__name__}.")
        return cls(
            id=str(spec.get("id") or ""),
            label=str(spec.get("label") or ""),
            icon=str(spec.get("icon") or ""),
            tooltip=str(spec.get("tooltip") or ""),
        )

    def to_dict(self) -> dict[str, t.Any]:
        """Serialize to the dict format consumed by ``answer_card.jsx``."""
        data: dict[str, t.Any] = {"id": self.id, "label": self.label}
        if self.icon:
            data["icon"] = self.icon
        if self.tooltip:
            data["tooltip"] = self.tooltip
        return data


class AnswerCard(CompiledComponent):
    """A structured answer card with view, Data and SQL tabs and footer actions.

    Place any Panel viewable in ``object`` (a chart, KPI, markdown, or layout),
    optionally attach tabular ``data`` (a DataFrame or zero-argument callable
    returning one), ``sources`` and ``sql``, and listen for user actions via
    :meth:`on_action`.

    The Data and SQL tabs are rendered lazily the first time they are opened,
    and Copy / Download fetch rows from Python on demand so large tables are
    not sent to the browser eagerly.
    """

    object = Child(allow_None=True, doc="The answer's primary Panel viewable, shown on its main tab.")

    footer_view = Child(allow_None=True, doc="Optional Panel viewable placed in the footer before secondary actions.")

    overlay = Child(allow_None=True, doc="Optional zero-size overlay viewable anchored to the footer, e.g. a popover menu.")

    title = param.String(default="", doc="Card heading shown as plain text.")

    caption = param.String(
        default="",
        doc="Subtitle under the title. Auto-built from row count, sources and kind_label when left empty.",
    )

    kind = param.Selector(
        default="chart",
        objects=["chart", "number", "data", "text", "code"],
        doc="Kind of answer, determining the primary tab label and default header icon.",
    )

    icon = param.String(default="", doc="Optional Material icon name overriding the default icon for kind.")

    kind_label = param.String(default="", doc="Optional human description appended to the auto-generated caption.")

    sources = param.List(default=[], doc="Source names appended to the auto-generated caption, e.g. ['sales'].")

    tab = param.Selector(default="chart", objects=list(ANSWER_TABS), doc="Currently selected tab.")

    tabs = param.List(default=[], doc="Ordered tab keys shown in the header switcher.")

    compact = param.Boolean(
        default=False,
        doc=(
            "Compact layout for narrow docks: moves tabs, Copy and Download into the overflow menu. "
            "Phone-width viewports always use it."
        ),
    )

    builds_on = param.String(
        default="",
        doc="Optional title of an earlier answer this card refines; renders a link button emitting 'builds_on'.",
    )

    data = param.Parameter(
        default=None,
        allow_None=True,
        doc="A pandas DataFrame, or a zero-argument callable returning one, powering the Data tab, Copy and Download.",
    )

    column_labels = param.Callable(
        default=None,
        allow_None=True,
        doc="Optional callable(column_name) -> label | None overriding humanized Data tab column headers.",
    )

    preview_rows = param.Integer(
        default=PREVIEW_ROWS,
        bounds=(1, None),
        doc="Initial rows displayed in the Data tab before expanding up to max_rows.",
    )

    max_rows = param.Integer(default=MAX_ROWS, bounds=(1, None), doc="Maximum rows displayed in the Data tab.")

    data_expanded = param.Boolean(
        default=False,
        doc="Whether the Data tab preview is expanded up to max_rows.",
    )

    copy_rows = param.Integer(default=COPY_ROWS, bounds=(1, None), doc="Maximum rows copied to the clipboard.")

    filename = param.String(default="answer", doc="Base filename (without .csv) for CSV downloads.")

    sql = param.String(default="", doc="Optional SQL query shown on the SQL tab with syntax highlighting.")

    sql_meta = param.String(default="", doc="Optional metadata shown at the bottom right of the SQL tab.")

    sql_action_label = param.String(
        default="",
        doc="Optional button label in the SQL tab footer (e.g. 'Open in SQL editor') emitting 'sql_action'.",
    )

    primary_action = param.String(default="", doc="Optional primary contained button label in the footer, emitting 'primary'.")

    primary_icon = param.String(default="add", doc="Material icon name for the primary button.")

    primary_menu = param.Boolean(
        default=False,
        doc="Whether the primary button includes a split-button caret emitting 'primary_menu'.",
    )

    primary_menu_tooltip = param.String(
        default="More options",
        doc="Tooltip and aria-label for the split-button caret.",
    )

    busy = param.Boolean(default=False, doc="Disables the primary button and shows a spinner while work runs.")

    status_label = param.String(
        default="",
        doc="Optional clickable status chip beside the primary button (e.g. 'Saved'), emitting 'status'.",
    )

    actions = param.List(
        default=[],
        doc="Secondary footer buttons as AnswerAction instances or dicts, emitting ('action', {'type': 'action', 'action': id}).",
    )

    more_actions = param.List(
        default=[],
        doc="Extra overflow menu items as AnswerAction instances, dicts or None dividers.",
    )

    _data_html = param.String(default="")

    _data_footer = param.String(default="")

    _data_can_expand = param.Boolean(default=False)

    _sql_html = param.String(default="")

    _has_data = param.Boolean(default=False)

    _more_items = param.List(default=[])

    _tab_meta = param.Dict(default={key: list(meta) for key, meta in ANSWER_TABS.items()})

    _rename = {
        "data": None,
        "column_labels": None,
        "preview_rows": None,
        "max_rows": None,
        "copy_rows": None,
        "filename": None,
        "kind_label": None,
        "sources": None,
        "more_actions": None,
    }

    _bundle = DIST_PATH / "AnswerCard.bundle.js"

    _esm = "answer_card.jsx"

    def __init__(self, object: t.Any = None, **params):
        if object is not None and "object" not in params:
            params["object"] = object
        kind = params.get("kind", "chart")
        params.setdefault("tab", kind)
        params.setdefault("sizing_mode", "stretch_width")
        params.setdefault("margin", 0)
        params["stylesheets"] = [
            _CARD_CSS,
            _TABLE_CSS,
            _SQL_CSS,
            *params.get("stylesheets", []),
        ]
        params.setdefault("css_classes", ["pa-answer-card", f"pa-answer-card-kind-{kind}"])
        self._explicit_caption = bool(params.get("caption"))
        self._explicit_tabs = "tabs" in params and bool(params["tabs"])
        self._action_callbacks: list[Callable[[str, dict[str, t.Any]], t.Any]] = []
        self._frame: t.Any = None
        self._syncing = False
        super().__init__(**params)
        self._sync_data_and_tabs(reset_html=True)
        self.param.watch(self._on_override, ["caption", "tabs"])

    def _process_param_change(self, params: dict[str, t.Any]) -> dict[str, t.Any]:
        changed = dict(params)
        if "actions" in changed:
            changed["actions"] = [AnswerAction.coerce(a).to_dict() for a in changed["actions"]]
        return super()._process_param_change(changed)

    def _read_frame(self) -> t.Any:
        source = self.data
        if source is None:
            return None
        if callable(source):
            try:
                source = source()
            except Exception:
                logger.exception("AnswerCard %r: reading its data callable failed.", self.title or self.name)
                return None
        return source if _is_frame(source) else None

    def _auto_caption(self) -> str:
        parts = []
        if self._frame is not None:
            parts.append(_count(len(self._frame), "row"))
        if self.sources:
            parts.append(f"from {', '.join(str(s) for s in self.sources)}")
        if self.kind_label:
            parts.append(self.kind_label)
        return " \u00b7 ".join(parts)

    def _compute_tabs(self) -> list[str]:
        tabs = [self.kind]
        if self.kind != "data" and self._frame is not None:
            tabs.append("data")
        if self.sql:
            tabs.append("sql")
        return tabs

    def _compute_more_items(self) -> list[dict[str, t.Any] | None]:
        # Items flagged "when" only show in a narrow (compact or phone-width) or wide card. The
        # browser picks, since only it knows the viewport; it drops dividers left dangling.
        items: list[dict[str, t.Any] | None] = []
        for key in self.tabs:
            label, icon = ANSWER_TABS[key]
            items.append(
                {
                    "label": f"Show {label.lower() if key != 'sql' else label}",
                    "icon": icon,
                    "tab": key,
                    "when": "narrow",
                }
            )
        if self._frame is not None:
            items.append(None)
            items.append({"label": "Copy data", "icon": "content_copy", "do": "copy", "when": "narrow"})
        if "sql" in self.tabs:
            items.append({"label": "Show SQL", "icon": "code", "tab": "sql", "when": "wide"})
        if self._frame is not None:
            items.append({"label": "Download CSV", "icon": "download", "do": "download"})
        extra = list(self.more_actions)
        if extra:
            if items:
                items.append(None)
            for entry in extra:
                if entry is None:
                    items.append(None)
                else:
                    action = AnswerAction.coerce(entry)
                    item: dict[str, t.Any] = {"label": action.label, "action": action.id}
                    if action.icon:
                        item["icon"] = action.icon
                    items.append(item)
        return items

    def _sync_data_and_tabs(self, *, reset_html: bool = False) -> None:
        self._frame = self._read_frame()
        updates: dict[str, t.Any] = {"_has_data": self._frame is not None}
        if not self._explicit_tabs:
            tabs = self._compute_tabs()
            updates["tabs"] = tabs
            if self.tab not in tabs:
                updates["tab"] = self.kind
        if not self._explicit_caption:
            updates["caption"] = self._auto_caption()
        if reset_html:
            updates["_data_html"] = ""
            updates["_data_footer"] = ""
            updates["_data_can_expand"] = False
            updates["_sql_html"] = ""
        self._syncing = True
        try:
            self.param.update(updates)
        finally:
            self._syncing = False
        self._fill_tab()
        self._more_items = self._compute_more_items()

    def _on_override(self, *events: param.parameterized.Event) -> None:
        # Setting caption or tabs pins them; setting them empty returns them to automatic.
        if self._syncing:
            return
        for event in events:
            if event.name == "caption":
                self._explicit_caption = bool(event.new)
            else:
                self._explicit_tabs = bool(event.new)
        if not (self._explicit_caption and self._explicit_tabs):
            self._sync_data_and_tabs()
        else:
            self._more_items = self._compute_more_items()

    @param.depends("data", "sources", "kind_label", "sql", "kind", watch=True)
    def _on_content_changed(self) -> None:
        self._sync_data_and_tabs(reset_html=True)

    @param.depends("more_actions", watch=True)
    def _on_menu_changed(self) -> None:
        self._more_items = self._compute_more_items()

    def update_data(self) -> None:
        """Re-read ``data`` (e.g. when ``data`` is a callable) and refresh caption and table.

        The Data tab, Copy and Download all use the rows read here, so they always agree.
        """
        self._sync_data_and_tabs(reset_html=True)

    def show_tab(self, name: str) -> None:
        """Switch to tab *name* if the card offers it."""
        if name in self.tabs:
            self.tab = name

    def _render_data(self) -> dict[str, t.Any]:
        if self._frame is None:
            return {"_data_html": "", "_data_footer": "", "_data_can_expand": False}
        total = len(self._frame)
        limit, can_expand = _preview_plan(
            total, self.preview_rows, self.max_rows, expanded=self.data_expanded
        )
        return {
            "_data_html": table_html(
                self._frame, self.column_labels, max_rows=limit, include_footer=False
            ),
            "_data_footer": _table_footer(min(limit, total), total),
            "_data_can_expand": can_expand,
        }

    @param.depends("preview_rows", "max_rows", "column_labels", "data_expanded", watch=True)
    def _on_data_display_changed(self) -> None:
        if self._frame is None:
            return
        if self.tab == "data" or (self.tab == self.kind and self.object is None):
            self.param.update(self._render_data())
        elif self._data_html:
            self.param.update(_data_html="", _data_footer="", _data_can_expand=False)

    @param.depends("tab", watch=True)
    def _fill_tab(self) -> None:
        tab = self.tab
        if self.tabs and tab not in self.tabs:
            self.tab = self.tabs[0]
            return
        if (tab == "data" or (tab == self.kind and self.object is None)) and not self._data_html:
            if self._frame is not None:
                self.param.update(self._render_data())
        elif tab == "sql" and not self._sql_html and self.sql:
            self._sql_html = sql_html(self.sql)

    def on_action(self, callback: Callable[[str, dict[str, t.Any]], t.Any]) -> None:
        """Register ``callback(kind, msg)`` for user actions on the card.

        ``kind`` is one of ``"primary"``, ``"primary_menu"``, ``"status"``,
        ``"builds_on"``, ``"sql_action"`` or ``"action"`` (carrying ``msg["action"]``).
        """
        self._action_callbacks.append(callback)

    def _emit(self, kind: str, msg: dict[str, t.Any]) -> None:
        for callback in list(self._action_callbacks):
            callback(kind, msg)

    def _copy_text(self) -> str | None:
        if self._frame is None:
            return None
        return frame_text(self._frame, sep="\t", max_rows=self.copy_rows)

    def _send_download(self) -> None:
        if self._frame is None:
            return
        self._send_msg(
            {"type": "download", "text": frame_text(self._frame, sep=","), "filename": f"{self.filename}.csv"}
        )

    def _allowed_action_ids(self) -> set[str]:
        ids = {AnswerAction.coerce(a).id for a in self.actions}
        for entry in self.more_actions:
            if entry is not None:
                ids.add(AnswerAction.coerce(entry).id)
        return ids

    def _handle_msg(self, msg: t.Any) -> None:
        if not isinstance(msg, dict):
            return
        # Gate every browser message against server-side state rather than trusting it blindly.
        kind = msg.get("type")
        if kind == "primary" and self.primary_action and not self.busy:
            self._emit("primary", {"type": "primary"})
        elif kind == "primary_menu" and self.primary_action and self.primary_menu:
            self._emit("primary_menu", {"type": "primary_menu"})
        elif kind == "status" and self.status_label:
            self._emit("status", {"type": "status"})
        elif kind == "builds_on" and self.builds_on:
            self._emit("builds_on", {"type": "builds_on"})
        elif kind == "sql_action" and self.sql and self.sql_action_label:
            self._emit("sql_action", {"type": "sql_action"})
        elif kind == "action":
            action_id = msg.get("action")
            if isinstance(action_id, str) and action_id in self._allowed_action_ids():
                self._emit("action", {"type": "action", "action": action_id})
        elif kind == "copy":
            # Always reply so the browser's pending clipboard promise settles.
            self._send_msg({"type": "copy", "text": self._copy_text()})
        elif kind == "download" and self._frame is not None:
            self._send_download()
        elif kind == "toggle_data" and self._frame is not None and self._data_can_expand:
            self.data_expanded = not self.data_expanded
        elif kind == "more":
            index = msg.get("index")
            items = self._more_items
            if type(index) is int and 0 <= index < len(items):
                item = items[index]
                if not isinstance(item, dict):
                    return
                if "tab" in item:
                    self.show_tab(item["tab"])
                elif item.get("do") == "download":
                    self._send_download()
                elif "action" in item:
                    action_id = item["action"]
                    if isinstance(action_id, str) and action_id in self._allowed_action_ids():
                        self._emit("action", {"type": "action", "action": action_id})


__all__ = [
    "ANSWER_TABS",
    "COPY_ROWS",
    "MAX_ROWS",
    "PREVIEW_ROWS",
    "UNITS",
    "AnswerAction",
    "AnswerCard",
    "format_value",
    "frame_text",
    "humanize",
    "sql_html",
    "table_html",
]
