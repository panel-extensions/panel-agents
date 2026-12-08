# Show guardrails

[pydantic-ai-harness guardrails](https://pydantic.dev/docs/ai/harness/guardrails/) check a run's prompt, output, and tool calls and results with guard callables, and decide what happens when a check fails: block, retry, redact (replace) or ask for approval. On their own they change the run silently; a person sees an error, a different answer or a redacted value without knowing a guardrail did it. `report_guardrail` wraps a guard so every verdict other than allow becomes a `GUARDRAIL_FIRED` event, shown in the chat, in a `GuardrailLog`, in a run's `SpanView`, and in recordings.

panel-agents knows nothing about the checks themselves. Any guard works: your own functions, the harness's detectors, or a service's guards such as those of [pydantic-ai-enkrypt](https://github.com/Anaconda-Labs/pydantic-ai-enkrypt).

## Report a guard

Wrap the guard where you pass it to a guardrail capability. As in the harness, a guard with two positional parameters is called with the run context and the value, as pydantic-ai-enkrypt's guards are, and one with a single parameter, such as the harness's detectors, with the value alone. It returns a `GuardrailResult` or a bool. A list of guards is wrapped guard by guard and still runs as a chain. The second argument names the guard in the UI and defaults to the function's name.

```python
from pydantic_ai import Agent
from pydantic_ai_enkrypt import Enkrypt
from pydantic_ai_harness import GuardrailResult, InputGuardrail, OutputGuardrail, ToolGuardrail
from pydantic_ai_harness.guardrails.detectors import personal_data

from panel_agents.adapters.pydantic_ai import AgentRunner, report_guardrail

enkrypt = Enkrypt()
agent = Agent(
    "openai:gpt-5.2",
    capabilities=[
        InputGuardrail(report_guardrail(enkrypt.injection_attack(), "Prompt injection")),
        ToolGuardrail(result_guard=report_guardrail(enkrypt.pii(entities=["pii"]), "Personal data")),
        OutputGuardrail(report_guardrail(enkrypt.toxicity(), "Toxicity")),
        InputGuardrail(report_guardrail(personal_data(), "Prompt redaction")),
    ],
)
runner = AgentRunner(agent)
```

Each event records the guard's name, the `stage` it checked (`input`, `output`, `tool_args` or `tool_result`), the `action` it took (`block`, `raise`, `retry`, `replace` or `approve`), its message and, for tool stages, the tool call. A blocked or raised verdict has severity `block` and counts as a problem of the run in `RunState.span`; a redaction or retry is a `warning`, and an `approve` verdict, which puts the call to a person with the guard's message as its reason, is `info`. A guard that raises, or a blocked output (which the harness raises as `OutputBlocked`), ends the run with an error, and its event is still recorded.

## Where they show

`AgentChat` adds a line under a finished run's last message, such as "1 guardrail fired: Redacted · Tool result (lookup_customer)", next to the usage line, coloured by the most severe event. `show_guardrails=False` leaves it out.

`GuardrailLog(state)` lists every guardrail event of a session, newest first, with the guard's name, what it did and its message. Put it beside the chat, for example in a sidebar:

```python
import panel as pn
from panel_agents import AgentChat, GuardrailLog

chat = AgentChat(runner=runner)
pn.ui.Page(main=[chat], sidebar=[GuardrailLog(runner.state)]).servable()
```

Guardrail messages often quote the flagged text, which an attacker may control, so they are always shown as plain text.

## Put a flagged call to a person

With `escalate=True`, a tool call the guard blocks is not refused but put to a person, as an approval whose card shows the guard's reason above the arguments. Approving runs the call, denying skips it, and the decision is recorded like any other approval.

```python
def large_refund(ctx, call):
    if call.name == "issue_refund" and call.args["amount"] > 500:
        return GuardrailResult.block("Refunds over 500 EUR need a second pair of eyes.")
    return GuardrailResult.allow()

agent = Agent(..., capabilities=[ToolGuardrail(guard=report_guardrail(large_refund, "Refund limit", escalate=True))])
```

Approving lets the call through only as the guard flagged it. If the approver edits the arguments and the guard still blocks them, the call is refused, since pydantic-ai cannot put an approved call to a person again. The guard also runs for calls an `ApprovalPolicy` sends for approval, so its reason is not skipped.

Escalation applies to the arguments of a tool call (`ToolGuardrail(guard=...)`), the only stage that can wait for a decision. It works alongside an `ApprovalPolicy`: the policy decides from the tool and its arguments in advance, the guardrail from what a check found. The request's reason is in `ApprovalRequest.flagged` and `ApprovalRequested.reason`.
