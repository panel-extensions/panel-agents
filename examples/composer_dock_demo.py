"""
Approvals and questions docked in the chat's composer.

    panel serve examples/composer_dock_demo.py

Runs without a model. "Post to Slack" asks for two approvals, shown one at
a time in the dock above the input, whose text box becomes the reason sent
with the decision; "Allow for this chat" in the ⋯ menu skips the question
for later posts. "Ask me a question" docks a clarifying question instead.
Messages typed while the answer runs wait as "Next: …" rows above the
input, where Edit puts one back in the box and × removes it. Each decision
leaves one line in the timeline where the call happened.

"Toggle a notice" shows a notice in the stack above the dock.

Add ``?as=alice`` to the URL to see a run someone else asked for: the dock
shows it read-only.
"""

from __future__ import annotations

import asyncio
import itertools
import json

import panel as pn

from panel_agents import AgentChat, ApprovalPolicy, ApprovalRule, Notice, RunState
from panel_agents import events as ev

pn.extension()


def app():
    # Built per session in a closure: the run keeps going after the served module is gone.
    state = RunState(flush_interval=0)
    ids = itertools.count()
    # The demo's tools are its own, so it trusts its own list of the ones that may be approved for the chat.
    policy = ApprovalPolicy(
        [ApprovalRule("slack_post_message", allow_for_chat=True), "send_email"],
        grantable=lambda name, tool_def: name in {"slack_post_message"},
    )
    conversation = "demo"


    def asker() -> str | None:
        return pn.state.session_args.get("as", [b""])[0].decode() or None


    def start(text: str) -> str:
        n = next(ids)
        run = f"run-{n}"
        state.apply_many([
            ev.RunStarted(run_id=run, user=asker(), conversation_id=conversation),
            ev.TextMessageStart(message_id=f"u-{n}", role="user", run_id=run),
            ev.TextMessageContent(message_id=f"u-{n}", delta=text, run_id=run),
            ev.TextMessageEnd(message_id=f"u-{n}", run_id=run),
        ])
        return run


    def say(run: str, text: str):
        msg = f"{run}-reply-{next(ids)}"
        state.apply_many([
            ev.TextMessageStart(message_id=msg, run_id=run),
            ev.TextMessageContent(message_id=msg, delta=text, run_id=run),
            ev.TextMessageEnd(message_id=msg, run_id=run),
        ])


    def call(run: str, tool: str, args: dict, result=None) -> str:
        call_id = f"{run}-{tool}-{next(ids)}"
        state.apply_many([
            ev.ToolCallStart(tool_call_id=call_id, tool_name=tool, run_id=run),
            ev.ToolCallArgs(tool_call_id=call_id, delta=json.dumps(args), run_id=run),
            ev.ToolCallEnd(tool_call_id=call_id, run_id=run),
        ])
        if result is not None:
            state.apply(ev.ToolCallResult(tool_call_id=call_id, content=result, run_id=run))
        return call_id


    async def settled(*call_ids: str, attr="approvals"):
        while any(getattr(state, attr)[c].status == "pending" for c in call_ids):
            await asyncio.sleep(0.1)


    async def post_to_slack(run: str):
        call(run, "query", {"table": "wind_turbines", "since": 2022}, result="3 rows")
        approvals = []
        for tool, args, description in [
            ("slack_post_message", {"channel": "#wind-ops", "text": "Texas leads with 9.4 GW added since 2022."},
             "Post a message to a Slack channel."),
            ("send_email", {"to": "dana@example.com", "subject": "Top 3 states by additions"}, "Send an email."),
        ]:
            call_id = call(run, tool, args)
            if not policy.requires_approval(tool, args, grants=state.chat_grants, scope=conversation):
                state.apply(ev.ToolCallResult(tool_call_id=call_id, content="done", run_id=run))
                continue
            state.apply(ev.ApprovalRequested(
                tool_call_id=call_id, tool_name=tool, args=args, description=description, run_id=run,
                grant=policy.grant_key(tool, args, conversation),
            ))
            approvals.append(call_id)
        await settled(*approvals)
        for call_id in approvals:
            request = state.approvals[call_id]
            if request.status == "approved":
                state.apply(ev.ToolCallResult(tool_call_id=call_id, content="done", run_id=run))
        done = [state.approvals[c].tool_name for c in approvals if state.approvals[c].status == "approved"]
        say(run, f"Done: {', '.join(done) or 'nothing'}.")
        state.apply(ev.RunFinished(run_id=run))


    async def ask_a_question(run: str):
        call_id = call(run, "ask_user_question", {})
        state.apply(ev.QuestionAsked(tool_call_id=call_id, tool_name="ask_user_question", run_id=run, questions=[
            {"header": "Years", "question": "Should 2026 count, though it is only half done?", "options": [
                {"label": "2022-2025", "description": "Complete years only"},
                {"label": "2022-2026 so far", "description": "Marks 2026 as partial"},
            ]},
        ]))
        await settled(call_id, attr="questions")
        request = state.questions[call_id]
        state.apply(ev.ToolCallResult(tool_call_id=call_id, content={a["header"]: a["selected"] for a in request.answers}, run_id=run))
        say(run, "Added a chart of capacity per year." if request.status == "answered" else "I left the chart as it was.")
        state.apply(ev.RunFinished(run_id=run))


    async def answer(text: str):
        run = start(text)
        await asyncio.sleep(0.5)
        if "question" in text.lower():
            await ask_a_question(run)
        elif "slack" in text.lower():
            await post_to_slack(run)
        else:
            await asyncio.sleep(3)
            say(run, f"Here is what I found about *{text}*.")
            state.apply(ev.RunFinished(run_id=run))


    chat = AgentChat(
        state, callback=answer, add_user_message=False, queue_while_running=True,
        placeholder="Ask about wind energy", tool_labels={"slack_post_message": "Post to Slack", "send_email": "Send email"},
        feed_params={"sizing_mode": "stretch_both", "min_height": 500},
    )


    def ask(text):
        async def submit():
            await chat.submit(text)

        pn.state.execute(submit)


    def toggle_notice(event):
        if "model" in chat.notices:
            chat.notices.clear("model")
        else:
            chat.notices.show("model", Notice(
                title="GPT-6 Luna is unavailable", text="Answering with GPT-6 Mini", severity="warning",
            ))

    buttons = pn.ui.Row(
        pn.ui.Button(label="Post to Slack", variant="outlined", on_click=lambda e: ask("Post the top-3 chart to Slack and email Dana")),
        pn.ui.Button(label="Ask me a question", variant="outlined", on_click=lambda e: ask("Ask me a question about the years")),
        pn.ui.Button(label="Toggle a notice", variant="text", on_click=toggle_notice),
        margin=(0, 0, 8, 0),
    )

    return pn.ui.Page(main=[pn.ui.Column(buttons, chat, sizing_mode="stretch_both", max_width=820)], title="Composer dock")


app().servable()
