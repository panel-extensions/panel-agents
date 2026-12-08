"""
Show what an agent's capabilities reported and told the model: a context
usage gauge, and notes such as loop nudges and near-limit warnings.
"""

from __future__ import annotations

from collections.abc import Iterable
from html import escape

from .. import events as ev
from ..capabilities import context_fraction
from .model_call import format_tokens

CONTEXT_CSS = """
.context-gauge {
  display: inline-flex; align-items: center; gap: 4px; margin-left: 0.75em; vertical-align: middle;
  white-space: nowrap;
}
.usage > .context-gauge:first-child { margin-left: 0; }
.context-gauge .bar {
  display: inline-block; width: 40px; height: 4px; border-radius: 2px; overflow: hidden;
  background: var(--mui-palette-action-disabledBackground, rgba(127, 127, 127, 0.25));
}
.context-gauge .fill { display: block; height: 100%; background: var(--mui-palette-primary-main, #1976d2); }
.context-gauge.warning .fill { background: var(--mui-palette-warning-main, #ed6c02); }
.context-gauge.error .fill { background: var(--mui-palette-error-main, #d32f2f); }
.usage.notices { color: var(--mui-palette-text-secondary, rgba(127, 127, 127, 0.9)); }
.usage.notices.warning { color: var(--mui-palette-warning-main, #ed6c02); }
"""

WARNING_AT = 0.75

ERROR_AT = 0.9


def context_label(event: ev.CapabilityReported) -> str:
    """'62% of 128k context' for a context usage measurement."""
    fraction = context_fraction(event.data)
    window = event.data.get("window_tokens")
    of = f" of {format_tokens(int(window), True)}" if isinstance(window, (int, float)) and window else ""
    return f"{fraction:.0%}{of} context" if fraction is not None else "Context unknown"


def context_gauge_html(event: ev.CapabilityReported | None) -> str:
    """A compact bar showing how much of the model's context window the last request used."""
    if event is None or (fraction := context_fraction(event.data)) is None:
        return ""
    level = "error" if fraction >= ERROR_AT else "warning" if fraction >= WARNING_AT else ""
    used, window = event.data.get("used_tokens"), event.data.get("window_tokens")
    title = event.summary or context_label(event)
    if isinstance(used, (int, float)) and isinstance(window, (int, float)):
        title = f"The last request used {int(used):,} of the model's {int(window):,} context tokens"
    width = max(0.0, min(fraction, 1.0)) * 100
    return (
        f'<span class="context-gauge {level}" title="{escape(title, quote=True)}" role="meter" '
        f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{width:.0f}">'
        f'<span class="bar"><span class="fill" style="width: {width:.1f}%"></span></span>'
        f"<span>{escape(context_label(event))}</span></span>"
    )


def notes_summary(notes: Iterable[ev.CapabilityReported | ev.NoticeInjected]) -> str:
    """'The agent was nudged out of a loop (2) · The agent was warned it is near its limits' for a run's footer."""
    counts: dict[str, int] = {}
    for note in notes:
        label = note.summary or note.kind
        counts[label] = counts.get(label, 0) + 1
    return " · ".join(f"{label} ({n})" if n > 1 else label for label, n in counts.items())


__all__ = ["CONTEXT_CSS", "context_gauge_html", "context_label", "notes_summary"]
