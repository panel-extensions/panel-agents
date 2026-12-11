# Show steps and answer cards

`StepList`, `AnswerCard` and `Snackbar` provide data-driven UI building blocks for agent runs that work with or without `AgentChat`:

- `StepList` folds one run's steps into a single summary sentence that opens to a row per step, optional model-call lines, a trace link and status notices below.
- `AnswerCard` wraps a chart, KPI or Panel viewable in a card with header metadata, lazy Data and SQL tabs, clipboard copy, CSV download and footer actions reported to Python.
- `Snackbar` displays a short confirmation bar at the foot of the viewport with optional action buttons and auto-hide.

All three use Material UI's theme tokens so they follow light and dark mode automatically.

## Show a run's steps with `StepList`

Feed `StepList` with `StepItem` and `Notice` dataclasses (or matching dicts). Expanding the list, revealing model calls or notice details, copying snippets and ticking elapsed timers while a step runs all happen in the browser without server round-trips:

```python
import time
import panel as pn

from panel_agents import Notice, NoticeAction, StepItem, StepList

steps = StepList(
    summary="Queried sales · drew a chart",
    status="success",
    duration=1.8,
    steps=[
        StepItem(
            id="s1",
            label="Ran a query",
            detail="sales: 12 rows",
            duration=0.45,
            code="SELECT region, SUM(revenue) FROM sales GROUP BY region",
            action_label="SQL on card",
        ),
        StepItem(
            id="s2",
            label="Drew a bar chart",
            detail="Revenue by region",
            duration=0.25,
        ),
    ],
    model_label="gpt-5 · 2 model calls",
    model_calls=[
        "gpt-5 · 1,200 in · 340 out · 0.6 s",
        "gpt-5 · 1,400 in · 180 out · 0.5 s",
    ],
    show_trace=True,
    notices=[
        Notice(
            severity="info",
            title="Filtered to active regions",
            text="Archived regions were excluded by default.",
            actions=(NoticeAction("Include archived", variant="contained"),),
        )
    ],
)

steps.on_toggle(lambda opened: print("Expanded:", opened))
steps.on_action(lambda kind, msg: print("Action:", kind, msg))

pn.ui.Page(title="Run steps", main=[steps]).servable()
```

While a run is active, set `status="running"` and pass the server start timestamp in `started=time.time()` (on `StepList` and on any running `StepItem`). Set `placeholder=True` to show an animated answer placeholder below the steps while the output is being built, or `show_steps=False` to render standalone notices without a step header.

To use `StepList` inside `AgentChat`, pass a `step_group` factory that wraps `StepList` in `chat.step_message(...)` and updates `steps`, `summary`, `status` and `notices` as tool calls progress.

## Present structured answers with `AnswerCard`

`AnswerCard` renders a primary Panel viewable (`object`) alongside optional tabular `data` (a `pandas.DataFrame` or a zero-argument callable returning one) and `sql`. The Data and SQL tabs render lazily on first click, and Copy / Download fetch rows from Python on demand:

```python
import pandas as pd
import panel as pn

from panel_agents import AnswerAction, AnswerCard, Snackbar

df = pd.DataFrame({"region": ["EMEA", "APAC"], "revenue_usd": [12500.5, 8300.0]})
snackbar = Snackbar()

card = AnswerCard(
    object=pn.pane.Markdown("### Revenue by region"),
    title="Revenue by region",
    kind="chart",
    kind_label="bar chart",
    sources=["sales"],
    data=df,
    sql="SELECT region, SUM(revenue_usd) FROM sales GROUP BY region",
    sql_meta="Ran at 14:30 on sales",
    primary_action="Save to dashboard",
    primary_menu=True,
    actions=[AnswerAction("refine", "Refine", icon="edit_note")],
    more_actions=[AnswerAction("comment", "Comment", icon="add_comment")],
)


def handle_action(kind, msg):
    if kind == "primary":
        card.status_label = "Saved"
        snackbar.show("Saved to dashboard", actions=[("Undo", lambda: setattr(card, "status_label", ""))])


card.on_action(handle_action)

pn.ui.Page(title="Answer card", main=[card, snackbar]).servable()
```

### Answer card slots and compact mode

- `footer_view` places a Panel viewable (such as rating buttons) in the card footer before secondary actions.
- `overlay` holds a zero-size Panel viewable (such as an anchored popover menu or scroll helper) inside the card footer.
- `compact=True` moves the tab switcher, Copy and Download into the overflow menu and renders secondary actions icon-only, fitting narrow drawers and sidebars.
- When `data` is a callable, call `card.update_data()` after the underlying data changes to refresh the caption and Data tab.

### Confirmations with `Snackbar`

`Snackbar` renders a fixed confirmation bar at the bottom of the viewport (`bottom=96` by default) and auto-hides after `duration` milliseconds (default `8000`; pass `0` or `None` to keep it open until dismissed). Message text is always escaped and rendered as plain text.
