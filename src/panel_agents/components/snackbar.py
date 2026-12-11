"""A transient confirmation bar at the foot of the viewport with optional actions."""

from __future__ import annotations

import typing as t
from collections.abc import Callable, Mapping, Sequence

import panel as pn
import panel_material_ui as pmui
import param
from panel.viewable import Viewer

from ..security import _escape_markdown, _plain_typography

#: Default time a snackbar stays visible before auto-hiding, in milliseconds.
SNACKBAR_DURATION = 8000


def _snackbar_styles(bottom: int) -> dict[str, str]:
    return {
        "position": "fixed",
        "left": "50%",
        "bottom": f"{bottom}px",
        "transform": "translateX(-50%)",
        "z-index": "1400",
        "width": "max-content",
        "max-width": "min(640px, calc(100vw - 32px))",
        "height": "auto",
        "align-items": "center",
        "gap": "4px",
        "padding": "4px 8px 4px 16px",
        "border-radius": "var(--mui-shape-borderRadius, 8px)",
        "background": "var(--mui-palette-text-primary)",
        "color": "var(--mui-palette-background-paper)",
        "box-shadow": "var(--mui-shadows-6)",
    }


def _normalize_actions(
    actions: Sequence[tuple[str, Callable[[], t.Any]]] | Mapping[str, Callable[[], t.Any]] | None,
) -> list[tuple[str, Callable[[], t.Any]]]:
    if actions is None:
        return []
    if isinstance(actions, Mapping):
        return [(str(label), cb) for label, cb in actions.items() if cb is not None]
    return [(str(label), cb) for label, cb in actions if cb is not None]


class Snackbar(Viewer):
    """A short confirmation toast at the foot of the page with optional action buttons.

    Call :meth:`show` with a message and optional ``actions`` (``[(label, callback), ...]``
    or ``{label: callback}``). Clicking an action button dismisses the bar and runs
    its callback via ``pn.state.execute``; the bar also dismisses itself after
    ``duration`` milliseconds when served in a live session.
    """

    duration = param.Integer(
        default=SNACKBAR_DURATION,
        bounds=(0, None),
        allow_None=True,
        doc="Auto-hide delay in milliseconds; 0 or None keeps the snackbar open until dismissed.",
    )

    bottom = param.Integer(
        default=96,
        bounds=(0, None),
        doc="Distance from the bottom of the viewport in pixels.",
    )

    visible = param.Boolean(default=False, doc="Whether the snackbar is currently visible.")

    def __init__(self, **params):
        super().__init__(**params)
        self._text = _plain_typography(
            "",
            variant="body2",
            margin=(4, 8, 4, 0),
            sx={"color": "inherit"},
            css_classes=["pa-snackbar-text"],
        )
        self._actions_row = pmui.Row(
            margin=0,
            styles={"align-items": "center", "gap": "2px"},
            css_classes=["pa-snackbar-actions"],
        )
        self._close = pmui.IconButton(
            icon="close",
            size="small",
            description="Dismiss",
            margin=0,
            sx={"color": "inherit"},
            css_classes=["pa-snackbar-close"],
        )
        self._close.on_click(lambda _event: self.hide())
        self._bar = pmui.Row(
            self._text,
            self._actions_row,
            self._close,
            visible=self.visible,
            margin=0,
            styles=_snackbar_styles(self.bottom),
            css_classes=["pa-snackbar"],
        )
        self._timer = None
        self.param.watch(self._sync_styles, "bottom")
        self.param.watch(self._sync_visible, "visible")

    def __panel__(self):
        return self._bar

    def _sync_styles(self, *_):
        self._bar.styles = _snackbar_styles(self.bottom)

    def _sync_visible(self, *_):
        self._bar.visible = self.visible
        if not self.visible:
            self._stop_timer()

    def show(
        self,
        text: str,
        actions: Sequence[tuple[str, Callable[[], t.Any]]] | Mapping[str, Callable[[], t.Any]] | None = None,
        *,
        duration: int | None = None,
    ) -> None:
        """Display *text* as plain text with optional *actions* buttons."""
        self._text.object = _escape_markdown(text)
        buttons = []
        for label, callback in _normalize_actions(actions):
            btn = pmui.Button(
                label=label,
                variant="text",
                size="small",
                margin=0,
                css_classes=["pa-snackbar-action"],
                sx={"textTransform": "none", "color": "primary.light"},
            )
            btn.on_click(lambda _event, cb=callback: self._act(cb))
            buttons.append(btn)
        self._actions_row.objects = buttons
        self._actions_row.visible = bool(buttons)
        self.visible = True
        self._restart_timer(self.duration if duration is None else duration)

    def hide(self) -> None:
        """Dismiss the snackbar and cancel any pending auto-hide timer."""
        self.visible = False
        self._stop_timer()

    def _act(self, callback: Callable[[], t.Any]) -> None:
        self.hide()
        pn.state.execute(callback)

    def _stop_timer(self) -> None:
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:
                pass
            self._timer = None

    def _restart_timer(self, delay: int | None) -> None:
        self._stop_timer()
        if not delay or delay <= 0:
            return
        if pn.state.curdoc is None or pn.state.curdoc.session_context is None:
            return
        self._timer = pn.state.add_periodic_callback(
            self.hide, period=delay, count=1, start=True
        )


__all__ = ["SNACKBAR_DURATION", "Snackbar"]
