# Let the agent ask questions

An agent that is unsure what the person wants can ask instead of guessing. pydantic-ai-harness's `AskUser` capability gives the model an `ask_user_question` tool for multiple-choice questions, and panel-agents shows each call as a `QuestionCard` in the chat. The run pauses until the person answers or skips, then continues as the same run with the answers as the tool's result.

## Ask through the chat

Give the agent `AskUser(answerer=None)`. Without an answerer of its own, `AskUser` defers every question to the host, and `AgentRunner` answers it from the UI:

```python
import panel as pn
from pydantic_ai import Agent
from pydantic_ai_harness import AskUser

from panel_agents import AgentChat
from panel_agents.adapters.pydantic_ai import AgentRunner

agent = Agent("anthropic:claude-sonnet-5-5", capabilities=[AskUser(answerer=None)])
runner = AgentRunner(agent)

AgentChat(runner=runner).servable()
```

The card lists each question with its options: radio buttons when one may be picked, checkboxes when the model allowed several. An "Other" field takes a typed answer instead, which the model receives in place of a label. "Send answer" stays disabled until every question has an answer; "Skip" tells the model the person declined, and it carries on with a choice of its own.

The questions and options are model output, so the card shows them as plain text: Markdown and HTML in them are displayed literally. Typed answers are checked as the harness checks them, without control characters or invisible formatting and at most 2,000 characters, so a bad answer is refused in the card instead of failing the run.

pydantic-ai-harness is optional. `AgentRunner` recognizes the tool by its name, `ask_user_question`, also with a prefix a `PrefixTools` capability adds, and imports the harness only while it answers a question.

## Where questions show

- In `AgentChat`, inside the tool call's card, which opens while it waits. The call is never folded into a group of finished steps, so the question and its answer stay in the conversation. Set `question_factory=None` to show questions read-only, or pass your own `(request, state) -> Viewable`. A `readonly` chat never answers.
- In `ApprovalQueue` and the approvals view of `AgentDrawer`, after the pending approvals. The queue's count and the drawer's badge and "actions wait for you" bar include them. `ApprovalQueue(show_questions=False)` leaves them out.
- In `SpanView` and `RunTrace`, with their answers; a redacted view shows only whether they were answered.

## Answer from code

`RunState.answer_question(tool_call_id, answers, user=None)` takes one dict per question, with its `header` and either the picked labels in `selected` or a typed `custom_answer`. `RunState.cancel_question(tool_call_id, reason=None, user=None)` declines. Both raise `ValueError` if the questions were already resolved or the answers do not fit them:

```python
request = runner.state.pending_questions[0]
runner.state.answer_question(request.tool_call_id, [
    {"header": "Region", "selected": ["EU"]},
    {"header": "Metrics", "custom_answer": "Revenue per store"},
], user="alice")
```

## What is recorded

A question is a `QuestionAsked` event and its answer a `QuestionAnswered` event, so both are in recordings and replay to the same state. `RunState.questions` maps tool call ids to `QuestionRequest` objects, with the `questions`, the `status` (`pending`, `answered` or `cancelled`), the `answers`, who answered and when; `answer_for(header)` gives one question's answer. The tool call's `ToolCallState.question` points at it and its status is `awaiting_answer` while it waits. `RunState.span(run_id).questions` lists a run's questions.

If the run is cancelled or fails while a question waits, the question is closed as not answered, with the run's error as its `reason`. An `AskUser` given an answerer of its own still answers its questions itself; the card then shows them read-only until the answer arrives, and records it as given by the run's answerer.
