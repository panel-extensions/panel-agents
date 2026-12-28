# Show steps and answer cards

`StepList`, `AnswerCard`, `NoticeStack` and `Snackbar` provide data-driven UI building blocks for agent runs that work with or without `AgentChat`:

- `StepList` shows one run's steps as a compact work log: a one-line header with the run's time, step count and summary that opens to one row per step, with details per row, model-call lines, a trace link and status notices below.
- `AnswerCard` wraps a chart, KPI or Panel viewable in a card with header metadata, lazy Data and SQL tabs, clipboard copy, CSV download and footer actions reported to Python.
- `NoticeStack` keeps notices about the chat (a model limit, a sign-in, an approval waiting, the queued question) in one stack docked on top of the chat's input.
- `Snackbar` displays a short confirmation bar at the foot of the viewport with optional action buttons and auto-hide.

All four use Material UI's theme tokens so they follow light and dark mode automatically.

## Show a run's steps with `StepList`

Feed `StepList` with `StepItem` and `Notice` dataclasses (or matching dicts). Expanding the list or a row, revealing model calls or notice details, copying snippets and ticking elapsed timers while a step runs all happen in the browser without server round-trips:

```python
import time
import panel as pn

from panel_agents import Notice, NoticeAction, StepItem, StepList

steps = StepList(
    summary="Queried sales, drew a chart",
    note="1 refused, retried",
    status="success",
    duration=1.8,
    steps=[
        StepItem(
            id="s1",
            label="Couldn't draw the chart",
            status="failed",
            detail="as revenue_map",
            duration=0.01,
            details='add_chart\nkind: "map"',
            error="Refused: the sales table has no coordinates.",
            note="Retried in a later step, which succeeded.",
        ),
        StepItem(
            id="s2",
            label="Ran a query",
            detail="sales: 12 rows",
            duration=0.45,
            code="SELECT region, SUM(revenue) FROM sales GROUP BY region",
            action_label="SQL on card",
        ),
        StepItem(
            id="s3",
            label="Changed the chart",
            detail="kind map → bar",
            duration=0.25,
            details="set_config revenue_chart",
            diff="- kind: map\n+ kind: bar",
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

The header reads "Worked for 1.8 s · 3 steps · queried sales, drew a chart", with `note` beside it in the error colour. Collapsed, failed and denied steps stay pinned under the header with their reason and `note`. Opened, each step is one 24 px row with its icon, `label`, muted `detail` and duration; a click or Enter on a row reveals its `details` (such as tool arguments), `diff` (lines starting with `-` or `+` are coloured), `code`, full `error`, `approval` and its link button. Only the latest `max_rows` steps (6 by default) are listed; earlier ones fold into an "N earlier steps" row, except failed ones. `variant="summary"` keeps the earlier look: the summary sentence with a taller row per step and the step links under the list.

While a run is active, set `status="running"` and pass the server start timestamp in `started=time.time()` (on `StepList` and on any running `StepItem`); the header then reads "Working 0:04 · step 5" in place of the summary and counts up in the browser. Set `placeholder=True` to show an animated answer placeholder below the steps while the output is being built, or `show_steps=False` to render standalone notices without a step header.

### Fold `AgentChat` steps into a `StepList`

`StepList` doesn't read `RunState` itself. To show the tool calls `AgentChat` folds together as a `StepList`, pass `AgentChat` a `step_group` factory. It is called with the chat and the agent's name and returns a row with a `message`, the folded `calls`, `expanded` (left `False`, since the row shows the steps itself), `update(calls)` and `release()`:

```python
from panel_agents import AgentChat, RunState, StepItem, StepList
from panel_agents.state import ToolCallState

# StepItem has no separate states for calls waiting on a person or cut off by the run's end.
STATUS = {"awaiting_approval": "pending", "awaiting_answer": "pending", "not_run": "stopped"}


class StepListGroup:
    def __init__(self, chat, user):
        self.steps = StepList(open=True)
        self.message = chat.step_message(self.steps, user)
        self.calls, self.expanded = [], False

    def update(self, calls):
        self.calls = list(calls)
        tools = [call for call in calls if isinstance(call, ToolCallState)]
        items = [
            StepItem(
                id=call.tool_call_id,
                label=call.tool_name,
                status=STATUS.get(call.status, call.status),
                error=call.error or "",
                details=call.args_text,
                duration=call.duration,
                started=call.started_at,
            )
            for call in tools
        ]
        running = any(item.status in ("running", "pending") for item in items)
        self.steps.param.update(steps=items, status="running" if running else "success", open=running)

    def release(self):
        pass


state = RunState()
chat = AgentChat(state, step_group=StepListGroup)
```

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
- `compact=True` moves the tab switcher, Copy and Download into the overflow menu and renders secondary actions icon-only, fitting narrow drawers and sidebars. On viewports narrower than 600 px the card always uses this layout.
- When `data` is a callable, call `card.update_data()` after the underlying data changes. It re-reads the rows that the caption, the Data tab, Copy and Download all use. An exception from the callable is logged and the card shows no rows.
- `caption` and `tabs` are built automatically until you set them. Setting either one pins it, and setting it back to empty makes it automatic again.
- Column headers come from `humanize`, which turns a trailing unit word into a parenthesized unit (`price_usd` becomes "Price (USD)"). Add your own units to `panel_agents.components.answer_card.UNITS`, or pass `column_labels` to label columns yourself.

### Confirmations with `Snackbar`

`Snackbar` renders a fixed confirmation bar at the bottom of the viewport (`bottom=96` by default) and auto-hides after `duration` milliseconds (default `8000`; pass `0` or `None` to keep it open until dismissed). Message text is always escaped and rendered as plain text.

## Keep notices above the input with `NoticeStack`

Every `AgentChat` has a `NoticeStack` docked on top of its input, `chat.notices` (also `drawer.notices` on an `AgentDrawer`). Show a `Notice` under an id and a group, and clear it when the state it describes ends:

```python
import panel as pn

from panel_agents import AgentDrawer, Notice, NoticeAction

pn.extension()

drawer = AgentDrawer(chat_params={"queue_while_running": True})

drawer.notices.show(
    "limit",
    Notice(
        title="GPT-6 Luna reached this month's limit",
        text="Answers use GPT-6 Mini until the 1st",
        severity="warning",
        actions=(NoticeAction(label="Change model", variant="text"),),
    ),
)
drawer.notices.show(
    "approval",
    Notice(title="Ask is waiting for your approval", icon="verified_user", actions=(NoticeAction(label="Review"),)),
    group="needs_you",
    on_action=lambda payload: drawer.param.update(open=True, tab="approvals"),
)

# Later, once the limit resets:
drawer.notices.clear("limit")
```

The stack follows a few fixed rules, so notices from different parts of an app look and behave alike:

- Every row has the same slots: an icon (the severity's unless the notice names one), a one-line title, a muted one-line description, up to two action buttons with the rest in a menu, and a dismiss button. Below 480 px the actions wrap under the title, and below 400 px the description gives way; both truncate with the full text in a tooltip.
- Groups keep a fixed order, `"environment"` (what the chat runs on) and then `"needs_you"`, set with `groups`. Within a group rows keep their arrival order, and showing a notice again under the same id updates it in place, so rows never trade places.
- At most `max_visible` rows (two) show. The rest wait behind an "N more" row with a dot per hidden notice in its severity's colour; Show opens them in place.
- Dismissing a row hides it until it is shown again with different content. Pass `dismissible=False` for a notice that explains why sending is held, and clear it when that ends.

`on_action(payload)` and `on_dismiss(payload)` on `show` run for that notice; `notices.on_action(callback)` sees every click and dismissal.

With `queue_while_running=True` questions sent while an answer runs wait in order as "Next: …" rows. Edit puts one back in the input, where sending changes it in place, and × removes it; they are sent one run at a time once the answer ends.

## Approvals and questions in the composer

What a run waits on, a held tool call or a clarifying question, is decided in a `PendingDock` on top of the chat's input, so it cannot scroll out of view. The dock shows the oldest item with a "1 of N" stepper when several wait; an approval shows what the call does and its arguments (editable) above Deny and Approve, and the input's text becomes the reason sent with the decision. The tool call keeps one line in the timeline: what it waits for while pending, and once settled the outcome, who decided and when. A call the run closed when it stopped reads "Not decided".

```python
from panel_agents import AgentChat, ApprovalPolicy
from panel_agents.adapters.pydantic_ai import AgentRunner

runner = AgentRunner(agent, approval_policy=ApprovalPolicy(["post_message", "delete_*"]))
chat = AgentChat(runner=runner, tool_labels={"post_message": "Post to Slack"})
```

Who may decide follows the runner's approval policy and the chat's `can_approve` and `can_answer` hooks, as in the cards; anyone else sees the docked item without its controls. A None `approval_factory` or a custom `question_factory` keeps those items inside the tool calls, and `dock_pending=False` keeps them all there.

### Custom approval cards in the dock

An app with an approval card of its own keeps it in the dock: the dock shows the `ApprovalCard` that `approval_factory` builds, while it still owns the order and the stepper, the input as the reason, the decision buttons and who may decide. Give the card a `preview` of what the call does, shown above the arguments, and `extra_actions` for decisions of its own beside Deny and Approve, such as a Change that denies the call and opens the app's editor. Its own `can_approve` can narrow who decides, here to the person who started the run:

```python
import panel as pn

from panel_agents import AgentChat, ApprovalAction, ApprovalCard

# Filled by the app where it starts each run for a signed-in user, never from what the model sends.
started_by: dict[str, str] = {}

channel_picker = pn.ui.Select(label="Channel", options=["#ops", "#data"], visible=False)


def started_it(request, user):
    requester = started_by.get(request.run_id)
    return requester is not None and user == requester


def open_channel_picker(request):
    channel_picker.param.update(value=request.args.get("channel"), visible=True)


def approval_card(request, state):
    card = ApprovalCard(request, state, can_approve=started_it)
    if request.tool_name == "post_message":
        # The channel is the model's choice: shown as plain text, never as Markdown or HTML.
        card.preview = pn.ui.Str(f"Posts the chart to {request.args.get('channel', 'no channel')}")
        card.extra_actions = [ApprovalAction("Change", on_decided=open_channel_picker)]
    return card


chat = AgentChat(runner=runner, approval_factory=approval_card)

pn.ui.Column(chat, channel_picker).servable()
```

The dock embeds the card and hides its reason field and buttons; Deny, Approve and each extra action sit in the dock's footer and decide with the reason typed in the input. An `ApprovalAction` approves or denies exactly as those do, and calls `on_decided` with the request only once the decision went through.

The card can narrow who decides but not widen it. The dock decides as its own `user` (the session's user by default), only the request it shows and only on its own `RunState`, and resolves it itself rather than through the card. The dock calls the card's `can_approve` and the chat's itself, each with the edited arguments for an edited call, and a card's override of `permitted` can only add a refusal; and the runner's policy still checks the decision in `RunState.resolve_approval`. If the card, its hooks, its request or the user changes between the click and the decision, nothing is decided and the typed reason stays with that request. A refused user sees the card without the footer and cannot edit its arguments. The factory must return an `ApprovalCard` for the request and state it is given, with `user` unset or equal to the dock's and its own buttons hidden; anything else, a wrapped card or a Markdown pane say, is never mounted, and the dock says the call cannot be decided there. An app whose approvals are not `ApprovalCard`s keeps them in the tool calls with `dock_pending=False`. No key decides an approval: Enter and the digit shortcuts only answer questions.

The `preview` is the app's own content and is shown as it is. Keep decision controls out of it, since only the dock's footer applies the dock's checks, and render the call's arguments, which the model chose, as plain text as above.

An `AgentDrawer` floats the same notices at the bottom centre of the page while it is closed. For a page with no chat on screen, place a stack yourself with `NoticeStack(placement="detached")`, or one that follows another with `NoticeStack(source=chat.notices, placement="detached")`.
