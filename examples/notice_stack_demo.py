"""
Notices about the chat, docked on top of its input.

    panel serve examples/notice_stack_demo.py

Runs without a model: each question gets a canned answer after a few
seconds, and a question sent meanwhile waits as the "Next: …" row. The
buttons on the left show and clear notices in the two groups. Close the
drawer and the same notices float at the foot of the page.
"""

from __future__ import annotations

import asyncio
import itertools

import panel as pn

from panel_agents import AgentDrawer, Notice, NoticeAction, RunState
from panel_agents import events as ev

pn.extension()

state = RunState(flush_interval=0)
ids = itertools.count()


async def answer(text: str):
    n = next(ids)
    run, msg = f"run-{n}", f"m-{n}"
    state.apply_many([
        ev.RunStarted(run_id=run),
        ev.TextMessageStart(message_id=f"u-{n}", role="user", run_id=run),
        ev.TextMessageContent(message_id=f"u-{n}", delta=text, run_id=run),
        ev.TextMessageEnd(message_id=f"u-{n}", run_id=run),
    ])
    await asyncio.sleep(3)
    state.apply_many([
        ev.TextMessageStart(message_id=msg, run_id=run),
        ev.TextMessageContent(message_id=msg, delta=f"Here is what I found about *{text}*.", run_id=run),
        ev.TextMessageEnd(message_id=msg, run_id=run),
        ev.RunFinished(run_id=run),
    ])


drawer = AgentDrawer(
    state=state, title="Ask", width=420, open=True, overlay_below=700,
    chat_params={"callback": answer, "add_user_message": False, "queue_while_running": True},
)
notices = drawer.notices

EXAMPLES = {
    "Model limit": ("limit", "environment", Notice(
        title="GPT-6 Luna reached this month's limit", text="Answers use GPT-6 Mini until the 1st",
        severity="warning", actions=(NoticeAction(label="Change model", variant="text"),),
    )),
    "Reconnecting": ("connection", "environment", Notice(
        title="Reconnecting", text="Sending waits until the connection is back", icon="sync",
    )),
    "Outside this chat": ("scope", "needs_you", Notice(
        title="Needs scada_raw, outside this chat", text="Add the table or ask in a new chat",
        actions=(NoticeAction(label="Add scada_raw", icon="add", variant="contained"), NoticeAction(label="Ask in a new chat", variant="text")),
    )),
    "Approval waiting": ("approval", "needs_you", Notice(
        title="Ask is waiting for your approval", text="Remove the Turbine Sites tile", icon="verified_user",
        actions=(NoticeAction(label="Review"),),
    )),
    "Failed answer": ("failed", "needs_you", Notice(
        title="The answer failed", text="The model timed out after 60 s", severity="error",
        details="TimeoutError: model request exceeded 60 s",
        actions=(
            NoticeAction(label="Retry", variant="contained"),
            NoticeAction(label="Retry with", menu=("GPT-6 Mini", "Claude Sonnet")),
            NoticeAction(label="Show details", variant="text", details=True),
        ),
    )),
}


def toggle(name):
    nid, group, notice = EXAMPLES[name]
    if nid in notices:
        notices.clear(nid)
    else:
        notices.show(nid, notice, group=group, dismissible=nid != "connection")


log = pn.ui.Typography("", variant="body2", margin=(8, 0))
notices.on_action(lambda kind, payload: setattr(log, "object", f"{kind}: {payload.get('label', payload['id'])}"))

buttons = [pn.ui.Button(label=name, variant="outlined", on_click=lambda e, n=name: toggle(n)) for name in EXAMPLES]
main = pn.ui.Column(
    pn.ui.Typography("Notice stack", variant="h5"),
    pn.ui.Typography("Toggle notices, then ask something twice in a row to queue the second question.", variant="body2"),
    *buttons,
    pn.ui.Row(drawer.toggle),
    log,
    margin=24,
)
drawer.main = main

pn.ui.Page(main=[drawer], title="Notice stack").servable()
