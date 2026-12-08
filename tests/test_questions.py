import asyncio
import json

import pytest

pytest.importorskip("pydantic_ai_harness")

from pydantic_ai import Agent
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.capabilities import PrefixTools
from pydantic_ai_harness import AskUser
from pydantic_ai_harness.ask_user import DECLINED, AskUserAnswer, AskUserResponse

from panel_agents import RunState, events as ev
from panel_agents.adapters.pydantic_ai import AgentRunner
from panel_agents.recording import dump_events, load_events

QUESTIONS = [
    {
        "header": "Region",
        "question": "Which region should the report cover?",
        "options": [{"label": "EU"}, {"label": "US", "description": "United States only"}],
    },
    {
        "header": "Metrics",
        "question": "Which metrics?",
        "options": [{"label": "Revenue"}, {"label": "Units"}, {"label": "Margin"}],
        "multi_select": True,
    },
]


def tool_returns(messages):
    return [p for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)]


def streaming(function):
    async def stream(messages, info):
        for i, part in enumerate(function(messages, info).parts):
            if isinstance(part, TextPart):
                yield part.content
            else:
                yield {i: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str(), tool_call_id=part.tool_call_id)}
    return FunctionModel(function, stream_function=stream)


def asking_model(questions=QUESTIONS, tool_name="ask_user_question"):
    def model(messages, info):
        returns = tool_returns(messages)
        if not returns:
            return ModelResponse(parts=[ToolCallPart(tool_name, {"questions": questions}, tool_call_id="q-1")])
        content = returns[-1].content
        return ModelResponse(parts=[TextPart(content if isinstance(content, str) else json.dumps(content, sort_keys=True))])
    return streaming(model)


def make_runner(answerer=None, **kwargs):
    agent = Agent(asking_model(**kwargs), capabilities=[AskUser(answerer=answerer)])
    return AgentRunner(agent, RunState(flush_interval=0))


def on_question(state, action):
    def callback(event):
        if isinstance(event, ev.QuestionAsked):
            asyncio.get_running_loop().call_soon(action, event)
    return state.subscribe(callback)


ANSWERS = [{"header": "Region", "selected": ["US"]}, {"header": "Metrics", "selected": ["Revenue", "Margin"]}]


async def test_answer_by_choice_continues_the_same_run():
    runner = make_runner()
    state = runner.state
    on_question(state, lambda e: state.answer_question(e.tool_call_id, ANSWERS, user="ann"))
    output = await runner.run("Build the report")

    assert json.loads(output) == {"Metrics": ["Revenue", "Margin"], "Region": ["US"]}
    assert len(state.runs) == 1 and state.runs[runner.run_id].status == "finished"
    request = state.questions["q-1"]
    assert (request.status, request.user, request.tool_name) == ("answered", "ann", "ask_user_question")
    assert request.questions[0]["options"][1] == {"label": "US", "description": "United States only"}
    assert request.answer_for("Metrics") == ["Revenue", "Margin"]
    assert state.tool_calls["q-1"].question is request
    assert state.tool_calls["q-1"].status == "success"
    assert not state.pending_questions


async def test_a_typed_answer_is_sent_as_the_custom_answer():
    runner = make_runner()
    state = runner.state
    answers = [{"header": "Region", "custom_answer": "  APAC\r\nand Oceania\t"}, ANSWERS[1]]
    on_question(state, lambda e: state.answer_question(e.tool_call_id, answers))
    output = json.loads(await runner.run("Build the report"))

    assert output["Region"] == ["APAC\nand Oceania"]
    assert state.questions["q-1"].answer_for("Region") == ["APAC\nand Oceania"]


async def test_cancel_tells_the_model_the_user_declined():
    runner = make_runner()
    state = runner.state
    on_question(state, lambda e: state.cancel_question(e.tool_call_id, user="ann"))
    assert await runner.run("Build the report") == DECLINED

    request = state.questions["q-1"]
    assert (request.status, request.user, request.answers) == ("cancelled", "ann", [])
    assert state.tool_calls["q-1"].status == "success"


async def test_answered_before_the_handler_waits():
    runner = make_runner()
    state = runner.state

    def callback(event):
        if isinstance(event, ev.QuestionAsked):
            state.answer_question(event.tool_call_id, ANSWERS)

    state.subscribe(callback)
    assert json.loads(await runner.run("Build the report"))["Region"] == ["US"]


@pytest.mark.parametrize("answers, message", [
    ([ANSWERS[0]], "Answer 'Metrics' first"),
    ([{"header": "Region", "selected": ["Asia"]}, ANSWERS[1]], "offers no option 'Asia'"),
    ([{"header": "Region", "selected": ["EU", "US"]}, ANSWERS[1]], "Pick one option"),
    ([{"header": "Region", "selected": ["EU"], "custom_answer": "x"}, ANSWERS[1]], "not both"),
    ([{"header": "Region", "custom_answer": "   "}, ANSWERS[1]], "empty"),
    ([{"header": "Region", "custom_answer": "a\x1b[2Jb"}, ANSWERS[1]], "control characters"),
    ([{"header": "Region", "custom_answer": "x" * 2001}, ANSWERS[1]], "longer than"),
    ([*ANSWERS, {"header": "Other", "selected": ["x"]}], "no question 'Other'"),
])
async def test_answers_that_do_not_fit_are_refused_and_the_run_keeps_waiting(answers, message):
    runner = make_runner()
    state = runner.state
    errors = []

    def answer(event):
        try:
            state.answer_question(event.tool_call_id, answers)
        except ValueError as e:
            errors.append(str(e))
        assert state.questions["q-1"].status == "pending"
        state.answer_question(event.tool_call_id, ANSWERS)

    on_question(state, answer)
    assert json.loads(await runner.run("Build the report"))["Region"] == ["US"]
    assert len(errors) == 1 and message in errors[0]


async def test_a_question_is_answered_once():
    runner = make_runner()
    state = runner.state
    on_question(state, lambda e: state.answer_question(e.tool_call_id, ANSWERS))
    await runner.run("Build the report")
    with pytest.raises(ValueError, match="already answered"):
        state.cancel_question("q-1")


async def test_cancelling_the_run_closes_the_question():
    runner = make_runner()
    on_question(runner.state, lambda e: runner.cancel())
    assert await runner.run("Build the report") is None

    state = runner.state
    request = state.questions["q-1"]
    assert (request.status, request.actor) == ("cancelled", "run")
    assert request.reason == state.runs[runner.run_id].error
    assert state.runs[runner.run_id].status == "cancelled"
    assert not state.pending_questions and not state.running


async def test_an_answerer_of_the_runs_own_answers_first():
    async def answerer(request):
        return AskUserResponse(answers=(
            AskUserAnswer(header="Region", selected=("EU",)), AskUserAnswer(header="Metrics", custom_answer="all of them"),
        ))

    runner = make_runner(answerer=answerer)
    output = json.loads(await runner.run("Build the report"))

    assert output == {"Metrics": ["all of them"], "Region": ["EU"]}
    request = runner.state.questions["q-1"]
    assert (request.status, request.actor) == ("answered", "answerer")
    assert request.answer_for("Region") == ["EU"] and request.answer_for("Metrics") == ["all of them"]
    assert not runner.state.pending_questions


async def test_a_prefixed_question_tool_is_matched_by_name():
    agent = Agent(
        asking_model(tool_name="team_ask_user_question"),
        capabilities=[PrefixTools(wrapped=AskUser(answerer=None), prefix="team")],
    )
    runner = AgentRunner(agent, RunState(flush_interval=0))
    state = runner.state
    on_question(state, lambda e: state.answer_question(e.tool_call_id, ANSWERS))
    assert json.loads(await runner.run("Build the report"))["Region"] == ["US"]
    assert state.questions["q-1"].tool_name == "team_ask_user_question"


async def test_other_deferred_calls_are_not_questions():
    from pydantic_ai.exceptions import CallDeferred
    from pydantic_ai.tools import DeferredToolRequests

    def model(messages, info):
        if not tool_returns(messages):
            return ModelResponse(parts=[ToolCallPart("ask_user_question", {"questions": QUESTIONS}, tool_call_id="q-1")])
        return ModelResponse(parts=[TextPart("done")])

    agent = Agent(streaming(model), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def ask_user_question(questions: list) -> str:
        raise CallDeferred()

    runner = AgentRunner(agent, RunState(flush_interval=0))
    output = await runner.run("Go")
    assert isinstance(output, DeferredToolRequests)
    assert not runner.state.questions


async def test_replaying_the_events_reproduces_the_answered_question(tmp_path):
    runner = make_runner()
    state = runner.state
    on_question(state, lambda e: state.answer_question(e.tool_call_id, ANSWERS, user="ann"))
    await runner.run("Build the report")

    dump_events(state.events, tmp_path / "run.jsonl")
    replayed = RunState.from_events(load_events(tmp_path / "run.jsonl"))
    request = replayed.questions["q-1"]
    assert (request.status, request.user, request.answers) == ("answered", "ann", state.questions["q-1"].answers)
    assert replayed.tool_calls["q-1"].question is request
    assert replayed.span(runner.run_id).questions == (request,)


def test_a_question_without_options_takes_a_typed_answer():
    state = RunState(flush_interval=0)
    state.apply(ev.QuestionAsked(tool_call_id="q", questions=[{"header": "Name", "question": "Name it?"}], run_id="r"))
    assert state.tool_calls["q"].status == "awaiting_answer"
    with pytest.raises(ValueError, match="Type an answer"):
        state.answer_question("q", [{"header": "Name", "selected": ["x"]}])
    state.answer_question("q", [{"header": "Name", "custom_answer": "Sales Q3"}])
    assert state.questions["q"].answer_for("Name") == ["Sales Q3"]
    assert state.tool_calls["q"].status == "running"


def test_answers_in_the_log_that_do_not_fit_change_nothing():
    state = RunState(flush_interval=0)
    state.apply(ev.QuestionAsked(tool_call_id="q", questions=QUESTIONS, run_id="r"))
    state.apply(ev.QuestionAnswered(tool_call_id="q", answers=[{"header": "Region", "selected": ["Mars"]}]))
    assert state.questions["q"].status == "pending"
    state.apply(ev.QuestionAnswered(tool_call_id="q", cancelled=True, reason="Not now"))
    state.apply(ev.QuestionAnswered(tool_call_id="q", answers=ANSWERS))
    assert (state.questions["q"].status, state.questions["q"].reason) == ("cancelled", "Not now")


def asked_state(questions=QUESTIONS):
    state = RunState(flush_interval=0)
    state.apply_many([
        ev.RunStarted(run_id="r"),
        ev.ToolCallStart(tool_call_id="q-1", tool_name="ask_user_question", run_id="r"),
        ev.ToolCallEnd(tool_call_id="q-1", run_id="r"),
        ev.QuestionAsked(tool_call_id="q-1", tool_name="ask_user_question", run_id="r", questions=questions),
    ])
    return state


def html_of(viewable):
    import panel as pn

    if isinstance(viewable, pn.viewable.Viewer):
        viewable = viewable.__panel__()
    texts = []
    for obj in viewable.select(lambda o: isinstance(o, (pn.pane.HTML, pn.pane.Markdown)) or hasattr(o, "object")):
        if isinstance(getattr(obj, "object", None), str):
            texts.append(obj.object)
    return "\n".join(texts)


def test_question_card_answers_by_picking_and_typing():
    from panel_agents import QuestionCard

    state = asked_state()
    card = QuestionCard(state.questions["q-1"], state, user="ann")
    assert card._send.disabled
    card.pick("Region", "EU")
    card.type_answer("Region", "Nordics")
    assert card._fields[0].choices.value is None
    card.pick("Metrics", "Units", "Margin")
    assert not card._send.disabled
    assert card.submit()
    request = state.questions["q-1"]
    assert (request.answer_for("Region"), request.answer_for("Metrics"), request.user) == (["Nordics"], ["Units", "Margin"], "ann")
    assert "Nordics" in html_of(card) and "Answered" in str(card._layout.objects[0].objects[0].objects[0].label)
    assert not card.submit() and "already answered" in card.error


def test_question_card_skip_and_without_custom_answers():
    from panel_agents import QuestionCard

    state = asked_state()
    card = QuestionCard(state.questions["q-1"], state, allow_custom=False)
    assert all(f.text is None for f in card._fields)
    assert card.cancel()
    assert state.questions["q-1"].status == "cancelled"
    assert card._layout.objects[0].objects[0].objects[0].label == "Skipped"


def test_question_text_is_escaped_in_the_summary():
    from panel_agents import QuestionCard

    state = asked_state([{"header": "X", "question": "<img src=x onerror=alert(1)>", "options": [{"label": "<b>a</b>"}, {"label": "b"}]}])
    card = QuestionCard(state.questions["q-1"], state, readonly=True)
    text = html_of(card)
    assert "<img" not in text and "&lt;img src=x onerror=alert(1)&gt;" in text and "&lt;b&gt;a&lt;/b&gt;" in text


def test_tool_call_card_shows_the_question_and_hides_it_when_redacted():
    from panel_agents import ToolCallCard
    from panel_agents.components.question import QuestionCard, question_factory

    state = asked_state()
    call = state.tool_calls["q-1"]
    card = ToolCallCard(call, state=state, question_factory=question_factory)
    assert not card.collapsed and "Needs answer" in card._header.object
    assert "Which region should the report cover?" in card._header.object
    assert not card._args_section.visible
    widget = card._question_card
    assert isinstance(widget, QuestionCard) and widget.embedded and not widget.readonly
    assert card._question.objects == [widget._layout]

    readonly = ToolCallCard(call, state=state)
    assert readonly._question_card.readonly

    redacted = ToolCallCard(call, state=state, redacted=True, question_factory=question_factory)
    assert "Which region" not in redacted._header.object
    assert "Which region" not in html_of(redacted._question)

    state.answer_question("q-1", ANSWERS)
    state.apply(ev.ToolCallResult(tool_call_id="q-1", content={"Region": ["US"]}, run_id="r"))
    assert card._question_card is widget and not card._result_section.visible
    assert "US" in html_of(widget)
    assert "US" not in html_of(redacted._question)


def test_chat_keeps_questions_unfolded_and_readonly_chats_do_not_answer():
    from panel_agents import AgentChat

    state = asked_state()
    chat = AgentChat(state)
    card = chat.view_for(state.tool_calls["q-1"])
    assert not card._question_card.readonly
    state.answer_question("q-1", ANSWERS)
    state.apply(ev.ToolCallResult(tool_call_id="q-1", content={}, run_id="r"))
    assert not chat._foldable(state.tool_calls["q-1"])

    replay = AgentChat(asked_state(), readonly=True)
    assert replay.view_for(replay.state.tool_calls["q-1"])._question_card.readonly


def test_queue_and_drawer_count_questions_with_approvals():
    from panel_agents import AgentDrawer, ApprovalQueue

    state = asked_state()
    state.apply(ev.ApprovalRequested(tool_call_id="a-1", tool_name="save", run_id="r"))
    queue = ApprovalQueue(state)
    assert queue._count.label == "2" and len(queue.question_cards) == 1
    assert not queue._approve_all.visible

    class Runner:
        def __init__(self, state):
            self.state = state

    drawer = AgentDrawer(Runner(state))
    assert drawer.toggle.count == 2 and drawer._pending_text.object == "2 actions wait for you"
    state.answer_question("q-1", ANSWERS)
    assert queue._count.label == "1" and queue.question_cards == []
    assert drawer.toggle.count == 1
    assert ApprovalQueue(state, show_questions=False)._count.label == "1"
