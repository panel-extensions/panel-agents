# Release Notes

## 0.2.0

Run UI components for agent apps, and visibility into what pydantic-ai-harness capabilities do during a run.

### Added

- **Run UI components:** `StepList`, `AnswerCard` and `Snackbar` for showing a run's steps, an answer with its data and SQL, and confirmations ([#78](https://github.com/panel-extensions/panel-agents/pull/78)). `AnswerCard` previews 10 rows of a table with a Show more toggle ([#79](https://github.com/panel-extensions/panel-agents/pull/79)).
- **Guardrail verdicts:** blocked, retried, redacted and approval-gated calls are shown in the chat, recorded in a `GuardrailLog` and attached to the run's span ([#73](https://github.com/panel-extensions/panel-agents/pull/73)).
- **Harness events:** `AgentRunner` surfaces pydantic-ai-harness events, injected notices and context usage, and calls an `ApprovalReviewer` already approved no longer show a card a person could deny ([#74](https://github.com/panel-extensions/panel-agents/pull/74)).
- **Clarifying questions:** a `QuestionCard` answers `AskUser` questions in the chat instead of ending the run ([#75](https://github.com/panel-extensions/panel-agents/pull/75)).
- **MCP OAuth:** an `httpx` auth for MCP clients that uses and refreshes stored per-user OAuth tokens ([#77](https://github.com/panel-extensions/panel-agents/pull/77)).

### Fixed

- **Model menu stacking:** the model picker's menu and tooltip render in the top layer, so later page content no longer covers them ([#76](https://github.com/panel-extensions/panel-agents/pull/76)).

## 0.1.3

A fix for the drawer toggle on light app bars.

### Fixed

- **Header toggle on a light app bar:** the drawer toggle took a fixed white text colour on any app bar, so it was invisible on a light one, such as a light-theme `pmui.Page` header or an app that styles its bar white. It now takes the app bar's own text colour and follows it when the theme changes.

## 0.1.2

Hooks for hosts that show a chat's folded steps their own way.

### Added

- **Custom step rows:** `AgentChat(step_group=...)` builds the row a run of folded steps is shown as, in place of the default "3 steps · 2.1s" row. A subclass can override `fold_steps(items)` to choose which steps fold together, `expand_steps(row, expanded)` shows or hides the folded steps' own messages, and `step_message(object, user)` builds a row's message styled like the chat's other steps.

## 0.1.1

Recording and replaying model calls in tests, a redesigned model picker, and tool calls cut off by a run error shown as not run.

### Added

- **Cassettes in tests:** `use_cassette(path, runner)` records a runner's model calls to a file the first time and plays them back from then on, with secrets scrubbed from the recording, a `PANEL_AGENTS_CASSETTE` environment variable to record again, a failure when playback diverges, and no recording of a missing cassette on CI.
- **Model picker pill and menu:** `ModelPicker` shows the picked model as a pill tinted with the theme's primary colour, with its icon (a globe by default), sized to sit beside Chips (`variant="compact"` keeps the plain-text button). Its menu opens under the pill, aligned to its right edge, and shows each model's id under its label, a check on the picked one and an optional `ModelChoice.tag` (e.g. "project default"), marks unavailable models with a blocked icon and the reason in the theme's warning colour, and lists host `actions` (a link or a callback, e.g. "Manage models in Admin") below a divider; `AgentChat.model_actions` passes them through. `ModelChoice.icon` sets a model's icon.

### Fixed

- A tool call cut off by a run error while its arguments were still streaming is shown as *Not run* (`ToolCallState.status == "not_run"`) in its card and the run trace, instead of failed. Host code that maps statuses with a lookup should handle the new value.

## 0.1.0

First release of panel-agents. Since 0.1.0b0 the components have gained model call traces, undo and redo of runs and artifact versions, a model picker, a document layout, a resizable drawer and mentions in the chat input.

### Added

- **Model calls and traces:** the chat shows each model call, `RunTrace` and `SpanView` show how a run was made (`RunState.span`), and model traces can be recorded (`ModelTraceRecorder`), continued from (`load_messages`), merged into older recordings (`merge_model_calls`) and played back to an agent with a `Cassette`.
- **Undo and redo:** `RunState` can undo and redo single steps and whole runs (`redo_run`), and refuses to undo a run over someone else's edits. Artifact versions are shown as a history grouped by run and can be persisted with `HistoryRecorder` and `load_history`; `drop_artifact_versions` drops the values of a document's older versions.
- **Who made a version:** every artifact version records its run, tool call, actor and user. `current_run_id()` and `current_tool_call_id()` give host code the ids of the run and tool call it executes in, and `RunState.user_run` groups a person's edits into a run.
- **Model picker:** people can pick the agent's model in the chat; a single model shows as a read-only label that keyboard and screen reader users can reach.
- **Document layout:** `AgentChat(layout="document")` shows a run's artifacts inline as `ArtifactCell`s, with `ArtifactAction` buttons that run front-end actions.
- **Mentions:** a host can mention items in the chat input (`Mention`). Each shows as a removable chip and is written into the message as `@name`.
- **Message placement:** `AgentChat` can place the user's messages and set parameters on every message (`user_placement`, `message_params`).
- **Approval labels:** approval cards and queues take configurable action labels.
- `SchemaForm` is public.
- `RunState(max_events=...)` caps the events a state keeps in memory.
- Recorders also write to a callable, for example one storing each record in a database, and log a failing sink instead of ending the run unless `on_error="raise"`. `load_events` and `load_state` read such records back from any iterable of record dicts.
- A documentation site at [panel-extensions.github.io/panel-agents](https://panel-extensions.github.io/panel-agents).

### Changed

- **AgentDrawer is resizable by default:** a handle along the drawer's left edge resizes it by dragging, or with the arrow keys once it has focus, between `min_resize_width` and `max_resize_ratio` of the window (240 px and 60% by default). A resize sets `width`, so a host can store it. Pass `resizable=False` to keep a fixed width.
- Inside `AgentDrawer` the chat is drawn flat, and the drawer stays on screen when the window is narrower than it.
- Long chat feeds are cheaper to build, append to and publish into, and finished steps fold without blinking.
- Failed runs and provider refusals are shown and logged instead of dropped, and the chat input stays focused and typeable during a run.
- Tool results that are JSON, YAML, code or tracebacks are shown as highlighted code blocks.

### Deprecated

- The `path` argument of `Recorder`, `load_events` and `load_state`; pass the sink or source as the first argument instead.

### Requirements

Python 3.12 or newer, Panel 1.11 or newer, panel-material-ui 0.17 or newer, pydantic 2.12 or newer, pandas, and pydantic-ai-slim 2.60 or newer for the pydantic-ai adapter.

## 0.1.0b0

First beta of panel-agents: Panel components for building user interfaces for AI agents, connected to agent frameworks through adapters that emit a small set of normalized events modelled on the AG-UI protocol.

### Highlights

- **Chat and run state:** `AgentChat` with streaming messages, tool-call cards that fold finished steps into a summary row, readable step labels (`tool_labels`), and a reactive `RunState` that works live, from a recording, or with any framework that has an adapter.
- **pydantic-ai adapter:** `AgentRunner` runs a pydantic-ai agent against the UI, including deferred tools and approvals.
- **Approvals:** declarative `ApprovalPolicy`/`ApprovalRule` per tool (by name or glob, with optional predicates and approvers), inline approval cards with editable arguments, and an approval queue. Decisions are enforced on the validated arguments and recorded once.
- **Artifacts:** versioned artifacts with text, table and structured diffs, document artifacts that a tool edits in place with apply and revert, and a pluggable `register_diff`.
- **UI actions:** `ActionRegistry` lets an agent call functions that act on the user's own Panel session, exposed to pydantic-ai through `ActionToolset`.
- **AgentDrawer:** an agent chat that docks beside an existing app, with artifacts, a pending-approvals bar and an overlay mode for narrow windows.
- **MCP:** `panel_agents.mcp.create_server` (the `mcp` extra) serves an agent, toolset or action registry over MCP, with approvals bound to each call and to the caller.
- **Security:** model and tool output is rendered inert by default: no raw HTML, no auto-loading images, math disabled, and only http, https and mailto links, each showing its full URL. See [Security](how-to/security.md).
- **Recordings:** `Recorder` and `load_state` record and replay sessions; recordings carry a format version.

### Requirements

Python 3.11 or newer, Panel 1.9 or newer, panel-material-ui 0.16 or newer, and pydantic-ai-slim 2.60 or newer for the pydantic-ai adapter.
