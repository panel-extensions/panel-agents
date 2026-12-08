# Show harness capabilities

[pydantic-ai-harness](https://pydantic.dev/docs/ai/harness/) capabilities change a run without saying so in the chat: `SpendLimits` records what each request cost, `ReportContextUsage` measures how full the context window is, `DetectLoops` nudges a model that repeats itself, `WarnNearLimits` warns it as limits approach, `ToolBudgets` refuses calls past a budget and the compaction strategies shorten the history the model is sent. `AgentRunner` turns all of this into events, so a person can see it and a recording keeps it.

panel-agents does not depend on the harness. It matches what the harness emits by name, so any harness version works and an older one simply reports less.

## Add capabilities

Give the agent its capabilities as usual and run it with an `AgentRunner`; nothing else is needed.

```python
from decimal import Decimal

import panel as pn
from pydantic_ai import Agent
from pydantic_ai_harness import DetectLoops, ReportContextUsage, SpendLimits, ToolBudgets, WarnNearLimits
from pydantic_ai_harness.spend_limits import Budget

from panel_agents import AgentChat
from panel_agents.adapters.pydantic_ai import AgentRunner

agent = Agent(
    "openai:gpt-5.2",
    capabilities=[
        SpendLimits(budgets=[Budget(usd=Decimal("5"), window="day")]),
        ReportContextUsage(),
        DetectLoops(),
        WarnNearLimits(max_iterations=20),
        ToolBudgets(per_tool={"search": 10}),
    ],
)
runner = AgentRunner(agent)
chat = AgentChat(runner=runner, show_notices=True)
pn.ui.Page(main=[chat]).servable()
```

Two kinds of event come out of a run:

- `CapabilityReported` for what a capability reports: a spend recorded, the context usage measured, a cache bust, a tool call its budget refused, compaction applied. It has the namespaced `kind` (`"spend_limits.recorded"`), a one-line `summary`, a `severity` and the event's own fields as `data`.
- `NoticeInjected` for what a capability told the model: a loop nudge, a near-limit warning, a system reminder. It has the `kind` (`"detect_loops.nudge"`), the `content` the model was given, a `summary` and a `severity`.

`RunInfo.capabilities` and `RunInfo.notices` hold them per run, and `RunInfo.notes` and `RunSpan.notes` list those a person should see, oldest first. Events nobody registered are kept too, as `info`, with a summary made from their kind.

## The context gauge

When the agent has `ReportContextUsage`, a finished run's usage line in `AgentChat` ends with a small bar showing how much of the model's context window its last request used, e.g. "62% of 128k context". It turns orange from 75% and red from 90%. Hide it with `AgentChat(show_context_usage=False)`. `RunInfo.context_usage`, `RunSpan.context_usage` and `RunState.context_usage` give the measurement itself; `SpanView` shows it in its header.

## Notes in the chat and the span

`SpanView` lists a run's notes under "Notes"; a notice expands to the text the model was given, shown as plain text. With `redacted=True` only the summaries are shown. `AgentChat(show_notices=True)` also summarizes them under the run's answer, e.g. "The agent was nudged out of a loop (2)". A report with severity `block`, such as a spent budget, counts as a problem of the run in `RunState.span`.

Frequent measurements, such as a spend recorded under budget or each context measurement, are `debug`: recorded, but not listed as notes. Change how a kind is shown, or add your own capability's events, with `register_capability_kind`:

```python
from panel_agents import register_capability_kind

register_capability_kind("spend_limits.recorded", severity="info")
register_capability_kind("my_capability.saved", severity="info", summary="Saved {path}")
```

The summary is a string formatted with the event's data, or a callable taking the data.

## Approvals another capability decides

`ApprovalReviewer` lets a second model approve low-risk calls that need approval. A call it approves never asks a person: the run's approval cards are only shown for the calls still undecided once the run's other deferred-call handlers had their say, and a call they decided is recorded with what decided it, `ApprovalRequest.actor`, e.g. "Approved · run_sql by ApprovalReviewer". Such a decision was made by the run itself, so the approval policy's `approvers` do not apply to it: if you restrict who may approve a tool, don't give the agent a handler that decides its calls, or have the handler leave them undecided. `AgentRunner` logs a warning when a run has both.

## Deny calls nobody answers

An unattended run would otherwise wait for a decision forever. Give the policy, or one rule, a `timeout` in seconds:

```python
from panel_agents import ApprovalPolicy, ApprovalRule

policy = ApprovalPolicy(["save_*", ApprovalRule("drop_table", timeout=60)], timeout=600)
runner = AgentRunner(agent, approval_policy=policy)
```

The card says "Denied automatically if nobody decides within 10 minutes". Once the time is up the call is denied with a reason such as "Nobody decided within 10 minutes." and `actor="timeout"`, and the run goes on. The harness's `DenyUnanswered` does not fire while `AgentRunner` is waiting for a person, so the policy's timeout is how you get the same behaviour in an app.

## Compaction keeps the transcript

A compaction capability returns the history as it left it, so `AgentRunner.messages`, which the next run continues from, holds the compacted history, as compaction expects. `AgentRunner.transcript` holds the whole conversation as it was made, with every message compaction dropped or shortened. Each request whose history was compacted adds a `compaction.applied` report to the run, e.g. "The history sent to the model was compacted from 121 to 22 messages", with the receipt the strategy left in `data["receipt"]` when it writes one.
