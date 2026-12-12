import json

import pandas as pd
import panel as pn
import panel_material_ui as pmui
import pytest

from panel_agents import RunState
from panel_agents import events as ev
from panel_agents.components.approval import ApprovalCard, approval_factory
from panel_agents.components.renderers import _TABLE_CSS
from panel_agents.components.tool_call import (
    ToolCallCard,
    _args_preview,
    _format_duration,
    _truncate,
)


@pytest.fixture
def state():
    return RunState(flush_interval=0)


def start(state, call_id="t1", name="run_query"):
    state.apply(ev.ToolCallStart(tool_call_id=call_id, tool_name=name, timestamp=100.0))
    return state.tool_calls[call_id]


def finish(state, content, call_id="t1", is_error=False, timestamp=101.5):
    state.apply(ev.ToolCallEnd(tool_call_id=call_id))
    state.apply(ev.ToolCallResult(tool_call_id=call_id, content=content, is_error=is_error, timestamp=timestamp))


def test_card_header_and_default_collapsed(state):
    call = start(state)
    card = ToolCallCard(call, state=state)
    assert card.collapsed
    assert card._step.collapsed
    assert card._step.status == "pending"
    assert "run_query" in card._header.object
    assert not card._args_section.visible
    assert not card._result_section.visible


def test_args_stream_into_existing_pane(state):
    call = start(state)
    card = ToolCallCard(call, state=state)
    args_pane = card._args
    state.apply(ev.ToolCallArgs(tool_call_id="t1", delta='{"sql": "SEL'))
    assert card._args_section.visible
    assert "SEL" in args_pane.object
    assert 'sql=&quot;SEL&quot;' in card._header.object
    state.apply(ev.ToolCallArgs(tool_call_id="t1", delta='ECT 1"}'))
    assert card._args is args_pane
    assert "SELECT 1" in args_pane.object


def test_success_renders_result_and_duration(state):
    call = start(state)
    card = ToolCallCard(call, state=state)
    finish(state, {"rows": 3})
    assert card._step.status == "success"
    assert card.collapsed
    assert card._result_section.visible
    assert card._result[0].object == '```json\n{"rows": 3}\n```'
    assert "1.5s" in card._header.object
    rendered = card._result[0]
    call.param.trigger("status")
    assert card._result[0] is rendered


def test_a_records_result_renders_as_a_table(state):
    call = start(state)
    card = ToolCallCard(call, state=state)
    finish(state, [{"state": "TX", "turbines": 3}, {"state": "IA", "turbines": 2}])
    assert card._step.status == "success"
    (table,) = card._result
    assert type(table) is pn.pane.DataFrame
    assert list(table.object.columns) == ["state", "turbines"]


def test_failure_expands_and_shows_error(state):
    call = start(state)
    card = ToolCallCard(call, state=state)
    finish(state, "Binder Error: no column qtr", is_error=True)
    assert card._step.status == "failed"
    assert not card.collapsed
    assert not card._step.collapsed
    assert card._error.visible
    assert card._error.severity == "error"
    assert card._error_text.object == "<pre>Binder Error: no column qtr</pre>"
    assert not card._result_section.visible
    assert "Failed" in card._header.object


def test_card_built_after_failure_starts_expanded(state):
    call = start(state)
    finish(state, "boom", is_error=True)
    card = ToolCallCard(call, state=state)
    assert not card.collapsed


def test_awaiting_approval_placeholder(state):
    state.apply(ev.ApprovalRequested(tool_call_id="t1", tool_name="drop_table", args={"table": "sales"}))
    card = ToolCallCard(state.tool_calls["t1"], state=state)
    assert not card.collapsed
    assert card._step.status == "pending"
    assert "Needs approval" in card._header.object
    assert card._approval.visible
    assert isinstance(card._approval[0], pmui.Alert)


def test_approval_factory_and_resolution(state):
    calls = []

    def factory(request, run_state):
        calls.append((request, run_state))
        return pn.pane.Markdown("approve?")

    call = start(state, name="drop_table")
    card = ToolCallCard(call, state=state, approval_factory=factory)
    assert not card._approval.visible
    state.apply(ev.ApprovalRequested(tool_call_id="t1", tool_name="drop_table", args={"table": "sales"}))
    assert not card.collapsed
    assert card._approval.visible
    assert card._approval[0].object == "approve?"
    assert calls == [(state.approvals["t1"], state)]
    state.resolve_approval("t1", approved=True, args={"table": "sales_tmp"})
    assert not card._approval.visible
    assert card._step.status == "running"
    assert "Edited" in card._header.object


def test_approval_card_replaces_the_argument_listing(state):
    state.apply(ev.ToolCallStart(tool_call_id="t1", tool_name="drop_table"))
    state.apply(ev.ToolCallArgs(tool_call_id="t1", delta='{"table": "sales"}'))
    cards = []
    card = ToolCallCard(state.tool_calls["t1"], state=state, approval_factory=lambda *a: cards.append(approval_factory(*a)) or cards[-1])
    assert card._args_section.visible
    state.apply(ev.ApprovalRequested(tool_call_id="t1", tool_name="drop_table", args={"table": "sales"}))
    assert isinstance(cards[-1], ApprovalCard) and not cards[-1]._title.visible
    assert not card._args_section.visible
    state.resolve_approval("t1", approved=True)
    assert card._args_section.visible


def test_denied(state):
    state.apply(ev.ApprovalRequested(tool_call_id="t1", tool_name="drop_table"))
    card = ToolCallCard(state.tool_calls["t1"], state=state)
    state.resolve_approval("t1", approved=False, reason="Too risky")
    assert card._step.status == "failed"
    assert "Denied" in card._header.object
    assert card._error.visible
    assert card._error.severity == "warning"
    assert card._error.object == "Too risky"


def test_large_string_result_is_truncated(state):
    call = start(state)
    card = ToolCallCard(call, state=state, max_chars=100)
    finish(state, "x" * 1000)
    assert len(card._result[0].object) == 100
    assert "100 of 1,000 characters" in card._hint.object


def test_large_dataframe_result_is_truncated(state):
    call = start(state)
    card = ToolCallCard(call, state=state, max_items=10)
    finish(state, pd.DataFrame({"a": range(50)}))
    assert len(card._result[0].object) == 10
    assert "10 of 50 rows" in card._hint.object


def test_dataframe_and_records_results_default_to_short_preview_with_toggle(state):
    card = ToolCallCard(start(state), state=state)
    finish(state, pd.DataFrame({"a": range(120)}))
    pane, footer = card._result[0].objects
    caption, button = footer.objects
    assert len(pane.object) == 10
    assert caption.object == "Showing 10 of 120 rows"
    assert button.label == "Show more"
    assert card._hint.object == ""

    button.clicks += 1
    assert len(pane.object) == 50
    assert caption.object == "Showing 50 of 120 rows"
    assert button.label == "Show less"

    rec_card = ToolCallCard(start(state, "t2"), state=state)
    finish(state, [{"a": i} for i in range(30)], "t2")
    rec_pane, rec_footer = rec_card._result[0].objects
    rec_caption, rec_button = rec_footer.objects
    assert len(rec_pane.object) == 10
    assert rec_caption.object == "Showing 10 of 30 rows"
    rec_button.clicks += 1
    assert len(rec_pane.object) == 30
    assert rec_caption.object == "30 rows"


def test_custom_dataframe_renderer_receives_max_items_and_hint(state):
    from panel_agents.components.renderers import _RENDERERS, register_renderer

    snapshot = list(_RENDERERS)
    try:
        register_renderer(lambda df, **_: pn.pane.Str(f"rows={len(df)}"), type=pd.DataFrame)

        card = ToolCallCard(start(state, "t1"), state=state, max_items=500)
        finish(state, pd.DataFrame({"a": range(200)}), "t1")
        assert card._result[0].object == "rows=200"
        assert card._hint.object == ""

        capped = ToolCallCard(start(state, "t2"), state=state, max_items=100)
        finish(state, pd.DataFrame({"a": range(200)}), "t2")
        assert capped._result[0].object == "rows=100"
        assert "100 of 200 rows" in capped._hint.object
    finally:
        _RENDERERS[:] = snapshot


def test_non_table_results_are_truncated_before_output_format(state, monkeypatch):
    from panel_agents.components import renderers, tool_call

    real_output_format = renderers.output_format
    seen = []

    def spy(value):
        seen.append(value)
        return real_output_format(value)

    monkeypatch.setattr(renderers, "output_format", spy)
    monkeypatch.setattr(tool_call, "output_format", spy)

    dict_card = ToolCallCard(start(state, "t1"), state=state, max_items=5)
    finish(state, {f"k{i}": i for i in range(200)}, "t1")
    assert len(seen) == 1
    assert isinstance(seen[0], dict) and len(seen[0]) == 5
    assert "5 of 200 keys" in dict_card._hint.object

    seen.clear()
    json_card = ToolCallCard(start(state, "t2"), state=state, max_chars=40)
    payload = json.dumps({"a": "x" * 500})
    finish(state, payload, "t2")
    assert len(seen) == 1
    assert isinstance(seen[0], str) and len(seen[0]) == 40
    assert f"40 of {len(payload):,} characters" in json_card._hint.object


def test_dataframe_result_renders_styled_table(state):
    card = ToolCallCard(start(state), state=state)
    finish(state, pd.DataFrame({"a": [1, 2]}))
    (pane,) = card._result.objects
    assert type(pane) is pn.pane.DataFrame
    assert not pane.index
    assert _TABLE_CSS in pane.stylesheets


def test_records_result_renders_styled_table(state):
    card = ToolCallCard(start(state), state=state)
    finish(state, [{"column": "order_id", "type": "BIGINT"}, {"column": "product", "type": "VARCHAR"}])
    (pane,) = card._result.objects
    assert type(pane) is pn.pane.DataFrame
    assert list(pane.object.columns) == ["column", "type"]
    assert len(pane.object) == 2


def test_nested_list_result_renders_json(state):
    card = ToolCallCard(start(state), state=state)
    finish(state, [{"a": [1, 2]}])
    assert card._result[0].object == '```json\n[{"a": [1, 2]}]\n```'


def test_long_result_collapses(state):
    card = ToolCallCard(start(state), state=state, max_lines=5)
    finish(state, list(range(100)))
    pane, button = card._result[0].objects
    assert "Show all 102 lines" in button.label


def test_error_is_shown_verbatim(state):
    card = ToolCallCard(start(state), state=state)
    finish(state, "Traceback (most recent call last):\n  File <x>\nValueError: **bad**", is_error=True)
    assert card._error.object == ""
    assert card._error_text.object == "<pre>Traceback (most recent call last):\n  File &lt;x&gt;\nValueError: **bad**</pre>"


def test_args_are_compact_json_with_code_blocks(state):
    card = ToolCallCard(start(state), state=state)
    state.apply(ev.ToolCallArgs(tool_call_id="t1", delta=json.dumps({"sql": "SELECT a\nFROM t", "limit": 5, "note": "x"})))
    assert card._args.object == '```json\n{"limit": 5, "note": "x"}\n```\n\nsql\n\n```sql\nSELECT a\nFROM t\n```'


def test_markdown_table_result_is_styled(state):
    card = ToolCallCard(start(state), state=state)
    finish(state, "| a | b |\n|---|---|\n| 1 | 2 |")
    (pane,) = card._result.objects
    assert isinstance(pane, pn.pane.Markdown)
    assert _TABLE_CSS in pane.stylesheets


def test_artifact_chips(state):
    call = start(state)
    card = ToolCallCard(call, state=state)
    assert not card._artifacts.visible
    state.apply(ev.ArtifactPublished(artifact_id="other", value=1, tool_call_id="t9"))
    state.apply(ev.ArtifactPublished(artifact_id="q", value="SELECT 1", kind="sql", title="Query", tool_call_id="t1"))
    assert card._artifacts.visible
    (chip,) = card._artifacts.objects
    assert chip.label == "Query"
    assert chip.icon == "code"
    state.artifacts.active = None
    chip.clicks += 1
    assert state.artifacts.active == "q"
    state.apply(ev.ArtifactPublished(artifact_id="q", value="SELECT 2", tool_call_id="t1"))
    assert card._artifacts.objects[0] is chip
    assert chip.label == "Query · v2"


def test_artifact_chips_follow_reset_store(state):
    call = start(state)
    card = ToolCallCard(call, state=state)
    state.artifacts = type(state.artifacts)()
    state.apply(ev.ArtifactPublished(artifact_id="q", value=1, tool_call_id="t1"))
    assert len(card._artifacts.objects) == 1


def test_store_looks_up_artifacts_by_tool_call(state):
    store = state.artifacts
    store.publish("a", 1, tool_call_id="t1")
    store.publish("b", 2, tool_call_id="t2")
    store.publish("b", 3, tool_call_id="t1")
    store.publish("a", 4, tool_call_id="t1")
    store.publish("a", 5)
    assert [(a.artifact_id, v.version) for a, v in store.published_by("t1")] == [("a", 2), ("b", 2)]
    assert [(a.artifact_id, v.value) for a, v in store.published_by("t2")] == [("b", 2)]
    assert store.published_by("t9") == []


def test_publish_only_updates_cards_of_affected_artifacts(state, monkeypatch):
    updates = []
    update = ToolCallCard._update_artifacts
    monkeypatch.setattr(ToolCallCard, "_update_artifacts", lambda self, *a: (updates.append(self.call.tool_call_id), update(self)))
    cards = [ToolCallCard(start(state, call_id), state=state) for call_id in ("t1", "t2", "t3")]
    state.apply(ev.ArtifactPublished(artifact_id="q", value=1, title="Query", tool_call_id="t1"))
    updates.clear()
    for n in range(20):
        state.publish_artifact("doc", n)
    assert updates == []
    state.apply(ev.ArtifactPublished(artifact_id="q", value=2, tool_call_id="t2"))
    assert sorted(updates) == ["t1", "t2"]
    assert cards[0]._artifacts.objects[0].label == "Query · v1"
    assert cards[1]._artifacts.objects[0].label == "Query · v2"
    assert not cards[2]._artifacts.visible


def test_collapsed_syncs_both_ways(state):
    card = ToolCallCard(start(state), state=state)
    card._step.collapsed = False
    assert not card.collapsed
    card.collapsed = True
    assert card._step.collapsed


def test_card_without_state(state):
    card = ToolCallCard(start(state))
    finish(state, "ok")
    assert card.published_artifacts() == []


def test_helpers():
    assert _args_preview({"a": 1, "b": "x  y\nz"}) == 'a=1, b="x y z"'
    assert _args_preview({"sql": "x" * 200}, max_length=20).endswith("…")
    assert _format_duration(None) == ""
    assert _format_duration(0.25) == "250ms"
    assert _format_duration(2.34) == "2.3s"
    assert _format_duration(125) == "2m 5s"
    assert _truncate([1, 2, 3], max_items=2) == ([1, 2], "Showing the first 2 of 3 items.")
    assert _truncate({"a": 1}) == ({"a": 1}, None)


def test_store_indexes_artifacts_it_starts_with_and_follows_replacement(state):
    store = state.artifacts
    store.publish("a", 1, tool_call_id="t1")
    copy = type(store)(artifacts=dict(store.artifacts))
    assert [a.artifact_id for a, _ in copy.published_by("t1")] == ["a"]
    store.artifacts = {}
    assert store.published_by("t1") == []
    store.publish("a", 2, tool_call_id="t1")
    assert [v.value for _, v in store.published_by("t1")] == [2]


def test_store_skips_artifacts_removed_in_place(state):
    store = state.artifacts
    store.publish("a", 1, tool_call_id="t1")
    del store.artifacts["a"]
    store.param.trigger("artifacts")
    assert store.published_by("t1") == []


def test_chips_follow_title_changes(state):
    card = ToolCallCard(start(state), state=state)
    state.apply(ev.ArtifactPublished(artifact_id="q", value=1, title="Query", tool_call_id="t1"))
    state.artifacts["q"].title = "Renamed"
    assert card._artifacts.objects[0].label == "Renamed"


def test_store_lookup_survives_undo_and_redo(state):
    store = state.artifacts
    store.publish("doc", "a", tool_call_id="t1", applied=True)
    store.publish("doc", "b", tool_call_id="t2", applied=True)
    store.mark_applied("doc", 1, action="undo")
    assert store["doc"].redo_version == 2
    assert [v.value for _, v in store.published_by("t2")] == ["b"]
    store.mark_applied("doc", 2, action="redo")
    assert [v.value for _, v in store.published_by("t1")] == ["a"]


def test_a_collapsed_card_renders_its_result_once_opened(state):
    card = ToolCallCard(start(state), state=state, _defer_result=True)
    finish(state, [{"a": 1}])
    assert card._result.objects == [] and not card._result_section.visible
    card.collapsed = False
    assert len(card._result.objects) == 1 and card._result_section.visible


def test_a_call_cut_off_by_a_run_error_shows_not_run_without_duration(state):
    state.apply(ev.RunStarted(run_id="r"))
    state.apply(ev.ToolCallStart(tool_call_id="t1", tool_name="run_query", run_id="r", timestamp=100.0))
    state.apply(ev.ToolCallArgs(tool_call_id="t1", delta='{"sql": "SEL', run_id="r"))
    card = ToolCallCard(state.tool_calls["t1"], state=state)
    state.apply(ev.RunError(run_id="r", message="refused", timestamp=103.0))
    assert "Not run" in card._header.object
    assert "Failed" not in card._header.object
    assert "tc-duration" not in card._header.object
    assert card._step.status == "pending"
    assert not card._error.visible
