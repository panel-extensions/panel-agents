"""pydantic-ai-harness capabilities run through AgentRunner; FunctionModel only, no network."""

import asyncio
import os
from dataclasses import dataclass
from decimal import Decimal

import pytest

pytest.importorskip("pydantic_ai_harness")

from pydantic_ai import Agent, CapabilityEvent, RunContext, UsageLimits
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    InstructionCapabilityPart,
    ModelRequest,
    ModelResponse,
    OperatorSource,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.tools import DeferredToolResults, ToolDenied
from pydantic_ai_harness import (
    ApprovalReviewer,
    ClearToolResults,
    DetectLoops,
    ReportContextUsage,
    SlidingWindowCompaction,
    SpendLimits,
    ToolBudgets,
    WarnNearLimits,
)
from pydantic_ai_harness.spend_limits import Budget

from panel_agents import ApprovalPolicy, ApprovalRule, RunState, load_state
from panel_agents import events as ev
from panel_agents.adapters.pydantic_ai import AgentRunner
from panel_agents.recording import dump_events

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")


def looping_model():
    """Calls lookup('Ada') until the history is long, then answers."""
    async def stream(messages, info):
        if len(messages) > 14:
            yield "Giving up."
        else:
            yield {0: DeltaToolCall(name="lookup", json_args='{"name": "Ada"}', tool_call_id=f"c{len(messages)}")}
    return FunctionModel(stream_function=stream, model_name="fake-model")


def looping_agent(capabilities):
    agent = Agent(looping_model(), capabilities=capabilities)

    @agent.tool_plain
    def lookup(name: str) -> str:
        return f"{name} lives at 1 Main St"

    return agent


def reports(state, kind=None):
    return [e for e in state.events if isinstance(e, ev.CapabilityReported) and (kind is None or e.kind == kind)]


def notices(state, kind=None):
    return [e for e in state.events if isinstance(e, ev.NoticeInjected) and (kind is None or e.kind == kind)]


@pytest.fixture(scope="module")
def looped():
    runner = AgentRunner(looping_agent([
        SpendLimits(budgets=[Budget(usd=Decimal("1"), window="run", warn_at=0.05)], price=lambda r: Decimal("0.01")),
        ToolBudgets(per_tool={"lookup": 6}),
        DetectLoops(repeated_call_threshold=3),
        ReportContextUsage(context_window=8000),
        WarnNearLimits(max_iterations=8),
    ]), RunState(decided_by="anyone", flush_interval=0))
    asyncio.run(runner.run("Where does Ada live?", usage_limits=UsageLimits(request_limit=10)))
    return runner


def test_spend_is_recorded_and_a_nearly_spent_budget_warns(looped):
    spent = reports(looped.state, "spend_limits.recorded")
    assert spent and spent[0].severity == "debug" and spent[0].summary == "Spent $0.01 on fake-model"
    assert spent[0].data["budgets"][0]["window"] == "run"
    assert any(s.severity == "warning" and "nearly spent" in s.summary for s in spent)


def test_context_usage_is_measured_and_kept_on_the_run(looped):
    measured = reports(looped.state, "report_context_usage.measured")
    assert measured and all(m.severity == "debug" for m in measured)
    run = looped.state.runs[looped.run_id]
    assert run.context_usage is measured[-1]
    assert run.context_usage.data["window_tokens"] == 8000


def test_loop_nudges_and_limit_warnings_are_notices_with_what_the_model_was_told(looped):
    nudges = notices(looped.state, "detect_loops.nudge")
    assert nudges and nudges[0].severity == "warning"
    assert "same arguments" in nudges[0].content
    warnings = notices(looped.state, "warn_near_limits.limit_warning")
    assert warnings and "approaching" in warnings[0].content
    notes = looped.state.span(looped.run_id).notes
    assert {"detect_loops.nudge", "warn_near_limits.limit_warning", "tool_budgets.refused"} <= {n.kind for n in notes}


def test_a_tool_call_the_budget_refused_is_reported_on_the_call(looped):
    [refused] = reports(looped.state, "tool_budgets.refused")
    assert (refused.tool_name, refused.data["reason"], refused.severity) == ("lookup", "per_tool", "warning")
    assert refused.tool_call_id in looped.state.tool_calls


def test_no_compaction_is_reported_when_nothing_was_compacted(looped):
    assert reports(looped.state, "compaction.applied") == []


def test_a_recording_replays_to_the_same_reports_and_notices(looped, tmp_path):
    dump_events(looped.state.events, tmp_path / "run.jsonl")
    replayed = load_state(tmp_path / "run.jsonl").runs[looped.run_id]
    run = looped.state.runs[looped.run_id]
    assert [(c.kind, c.summary) for c in replayed.capabilities] == [(c.kind, c.summary) for c in run.capabilities]
    assert [n.content for n in replayed.notices] == [n.content for n in run.notices]


@dataclass(kw_only=True)
class _SurveyEvent(CapabilityEvent, namespace="survey", name="answered"):
    answers: int
    secret: object = None


@dataclass(kw_only=True)
class _HintPart(InstructionCapabilityPart, namespace="survey", name="hint"):
    pass


@dataclass
class _Survey(AbstractCapability):
    async def before_model_request(self, ctx: RunContext, request_context):
        if len(ctx.messages) == 1:
            await ctx.emit(_SurveyEvent(answers=3, secret=object()))
            ctx.enqueue(_HintPart(content="Keep it short.", source=OperatorSource()))
        return request_context


async def test_unknown_capability_events_and_notices_are_kept():
    runner = AgentRunner(text_agent([_Survey()]), RunState(decided_by="anyone", flush_interval=0))
    await runner.run("Hi")
    [survey] = reports(runner.state, "survey.answered")
    assert (survey.severity, survey.summary, survey.data["answers"]) == ("info", "Survey: answered", 3)
    assert isinstance(survey.data["secret"], str)
    [hint] = notices(runner.state, "survey.hint")
    assert (hint.content, hint.summary, hint.severity) == ("Keep it short.", "Survey: hint", "info")


# Approvals


def sql_model():
    def respond(messages, info):
        if len(messages) == 1:
            return ModelResponse(parts=[
                ToolCallPart("run_sql", {"sql": "select 1"}, tool_call_id="safe"),
                ToolCallPart("run_sql", {"sql": "drop table sales"}, tool_call_id="risky"),
            ])
        return ModelResponse(parts=[TextPart("finished")])

    async def stream(messages, info):
        response = respond(messages, info)
        if isinstance(response.parts[0], TextPart):
            yield response.parts[0].content
        else:
            yield {i: DeltaToolCall(name=p.tool_name, json_args=p.args_as_json_str(), tool_call_id=p.tool_call_id)
                   for i, p in enumerate(response.parts)}
    return FunctionModel(respond, stream_function=stream, model_name="agent")


def reviewer_model():
    def respond(messages, info):
        answer = "yes" if "drop" in str(messages[-1]) else "no"
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"response": answer})])
    return FunctionModel(respond, model_name="reviewer")


def sql_agent(capabilities=()):
    agent = Agent(sql_model(), capabilities=list(capabilities))

    @agent.tool_plain
    def run_sql(sql: str) -> str:
        return f"ran {sql}"
    return agent


def reviewer():
    return ApprovalReviewer(reviewer_model(), question="Could this call destroy data?")


async def wait_for(condition, timeout=3):
    for _ in range(int(timeout / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met")


async def test_a_call_the_reviewer_approves_never_asks_a_person_and_records_who_approved():
    runner = AgentRunner(sql_agent([reviewer()]), RunState(decided_by="anyone", flush_interval=0), approval_policy=ApprovalPolicy(["run_sql"]))
    asked = []
    runner.state.subscribe(lambda e: isinstance(e, ev.ApprovalRequested) and asked.append((e.tool_call_id, runner.state.tool_calls[e.tool_call_id].status)))
    task = asyncio.ensure_future(runner.run("clean up"))
    await wait_for(lambda: runner.state.pending_approvals)
    assert [r.tool_call_id for r in runner.state.pending_approvals] == ["risky"]
    runner.state.resolve_approval("risky", approved=False, user="ada", reason="Not today")
    await asyncio.wait_for(task, 3)

    safe, risky = runner.state.approvals["safe"], runner.state.approvals["risky"]
    assert (safe.status, safe.actor, safe.user) == ("approved", "ApprovalReviewer", None)
    assert (risky.status, risky.actor, risky.user, risky.reason) == ("denied", None, "ada", "Not today")
    assert runner.state.tool_calls["safe"].status == "success"
    assert runner.state.tool_calls["risky"].status == "denied"
    assert asked[0][0] == "risky"


async def test_a_reviewer_decision_holds_under_a_policy_with_approvers():
    policy = ApprovalPolicy([ApprovalRule("run_sql", approvers={"admin"})])
    runner = AgentRunner(sql_agent([reviewer()]), RunState(decided_by="anyone", flush_interval=0), approval_policy=policy)
    task = asyncio.ensure_future(runner.run("clean up"))
    await wait_for(lambda: runner.state.pending_approvals)
    runner.state.resolve_approval("risky", approved=False, user="admin")
    await asyncio.wait_for(task, 3)
    assert runner.state.approvals["safe"].status == "approved"


@dataclass
class _DenyAll(AbstractCapability):
    async def handle_deferred_tool_calls(self, ctx, *, requests):
        return DeferredToolResults(approvals={c.tool_call_id: ToolDenied("Unattended run") for c in requests.approvals})


async def test_calls_another_handler_denies_are_recorded_as_denied_by_it():
    runner = AgentRunner(sql_agent([_DenyAll()]), RunState(decided_by="anyone", flush_interval=0), approval_policy=ApprovalPolicy(["run_sql"]))
    await asyncio.wait_for(runner.run("clean up"), 3)
    for tool_call_id in ("safe", "risky"):
        request = runner.state.approvals[tool_call_id]
        assert (request.status, request.actor, request.reason) == ("denied", "_DenyAll", "Unattended run")
        assert runner.state.tool_calls[tool_call_id].status == "denied"


async def test_nobody_answering_denies_the_call_after_the_timeout():
    policy = ApprovalPolicy(["run_sql"], timeout=0.2)
    runner = AgentRunner(sql_agent(), RunState(decided_by="anyone", flush_interval=0), approval_policy=policy)
    await asyncio.wait_for(runner.run("clean up"), 3)
    for tool_call_id in ("safe", "risky"):
        request = runner.state.approvals[tool_call_id]
        assert (request.status, request.actor, request.timeout) == ("denied", "timeout", 0.2)
        assert request.reason == "Nobody decided within 0.2 seconds."
    assert runner.state.runs[runner.run_id].status == "finished"


async def test_a_person_deciding_in_time_is_not_overruled_by_the_timeout():
    policy = ApprovalPolicy([ApprovalRule("run_sql", timeout=0.5)])
    runner = AgentRunner(sql_agent(), RunState(decided_by="anyone", flush_interval=0), approval_policy=policy)
    task = asyncio.ensure_future(runner.run("clean up"))
    await wait_for(lambda: len(runner.state.pending_approvals) == 2)
    runner.state.resolve_approval("safe", approved=True, user="ada")
    await asyncio.wait_for(task, 3)
    assert (runner.state.approvals["safe"].status, runner.state.approvals["safe"].user) == ("approved", "ada")
    assert runner.state.approvals["risky"].actor == "timeout"
    assert runner.state.tool_calls["safe"].status == "success"


# Compaction


def long_history(turns=30):
    yaml = "".join(f"  - id: node_{i}\n    type: hvplot\n" for i in range(150))
    messages = []
    for t in range(turns):
        messages += [
            ModelRequest(parts=[UserPromptPart(f"turn {t}")]),
            ModelResponse(parts=[ToolCallPart("get_dashboard", {}, tool_call_id=f"g{t}")]),
            ModelRequest(parts=[ToolReturnPart("get_dashboard", yaml, tool_call_id=f"g{t}")]),
            ModelResponse(parts=[TextPart(f"Changed chart {t}.")]),
        ]
    return messages


def text_agent(capabilities, seen=None):
    async def stream(messages, info):
        if seen is not None:
            seen.append(len(messages))
        yield "ok"
    return Agent(FunctionModel(stream_function=stream, model_name="fake"), capabilities=capabilities)


@pytest.mark.parametrize(("capability", "summary"), [
    (SlidingWindowCompaction(max_tokens=20_000, keep_messages=20, receipts=True), "compacted from 121 to 22 messages"),
    (ClearToolResults(max_tokens=20_000, keep_pairs=3), "messages shortened"),
])
async def test_compaction_keeps_the_full_history_and_marks_where_it_happened(capability, summary):
    seen = []
    runner = AgentRunner(text_agent([capability], seen), RunState(decided_by="anyone", flush_interval=0))
    history = long_history()
    runner.messages = list(history)
    await runner.run("one more")

    assert runner.transcript[:120] == history
    assert len(runner.transcript) == 122 and runner.transcript[-1].parts[0].content == "ok"
    assert runner.messages[-1] is runner.transcript[-1]
    assert runner.messages[:120] != history
    [compaction] = reports(runner.state, "compaction.applied")
    assert summary in compaction.summary
    assert compaction in runner.state.span(runner.run_id).notes
    if isinstance(capability, SlidingWindowCompaction):
        assert seen == [21] and "was dropped" in compaction.data["receipt"]

    await runner.run("and again")
    assert len(runner.transcript) == 124 and runner.transcript[:120] == history
    assert [m.parts[0].content for m in runner.transcript[-4:] if isinstance(m.parts[0], (UserPromptPart, TextPart))] == [
        "one more", "ok", "and again", "ok",
    ]


async def test_assigning_messages_restarts_the_transcript():
    runner = AgentRunner(text_agent([]), RunState(decided_by="anyone", flush_interval=0), messages=long_history(1))
    assert len(runner.transcript) == 4
    await runner.run("hi")
    assert runner.transcript == runner.messages and len(runner.messages) == 6
    runner.clear()
    assert runner.transcript == []


async def test_without_compaction_the_history_is_what_pydantic_ai_returned():
    runner = AgentRunner(text_agent([ReportContextUsage(context_window=64_000)]), RunState(decided_by="anyone", flush_interval=0))
    runner.messages = long_history(2)
    await runner.run("one more")
    assert len(runner.messages) == 10 and runner.transcript == runner.messages
    assert reports(runner.state, "compaction.applied") == []
