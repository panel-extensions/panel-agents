"""A stack of notices docked on top of a chat's composer, or floating at the foot of the page.

Every notice has the same slots (icon, title, description, actions,
dismiss) and is shown under an id within a group. Groups keep a fixed order
and rows keep their arrival order within a group, so showing a notice again
under the same id updates it in place and rows never trade places. At most
``max_visible`` rows show; the rest wait behind one "N more" row that opens
them in place in the browser.
"""

from __future__ import annotations

import hashlib
import json
import typing as t
from collections.abc import Callable
from dataclasses import dataclass

import param

from ._compiled import DIST_PATH, CompiledComponent
from .step_list import Notice, _valid_index

#: The default group order: what the chat runs on, then what needs the person.
NOTICE_GROUPS = ("environment", "needs_you")

NoticeCallback = Callable[[dict[str, t.Any]], t.Any]


@dataclass
class _Entry:
    id: str
    group: str
    notice: Notice
    dismissible: bool
    seq: int
    on_action: NoticeCallback | None
    on_dismiss: NoticeCallback | None

    @property
    def signature(self) -> str:
        return json.dumps(self.notice.to_dict(), sort_keys=True)

    @property
    def rev(self) -> str:
        """Identifies the content the browser drew, so a click on a since-replaced row is ignored."""
        return hashlib.sha1(f"{self.group}\0{self.signature}".encode()).hexdigest()[:12]


class NoticeStack(CompiledComponent):
    """Notices about the chat as one stack of rows in a fixed group order.

    Show a notice with :meth:`show` under an id and a group, and remove it
    with :meth:`clear`. Dismissing a row hides it until it is shown again
    with different content. ``placement="attached"`` joins the rows into one
    card meant to sit on top of a composer (``AgentChat`` docks one there);
    ``"detached"`` floats them as separate cards at the bottom centre of the
    page, for pages with no composer on screen.

    A detached stack can follow another one with ``source``: it shows the
    source's notices and sends clicks and dismissals back to it, e.g. to
    keep a chat's notices in view while its drawer is closed.
    """

    groups = param.List(default=list(NOTICE_GROUPS), item_type=str, doc="""
        Group names in the order their notices are shown.""")

    max_visible = param.Integer(default=2, bounds=(1, None), doc="""
        How many rows show before the rest wait behind an "N more" row.""")

    expanded = param.Boolean(default=False, doc="""
        Whether the rows past ``max_visible`` are shown. The browser syncs
        it back when the person clicks Show or Show fewer.""")

    placement = param.Selector(default="attached", objects=["attached", "detached"], doc="""
        attached: one card whose last row tucks under the composer below
        it. detached: separate cards fixed at the bottom centre of the page.""")

    bottom = param.Integer(default=24, bounds=(0, None), doc="""
        Distance of a detached stack from the bottom of the viewport in pixels.""")

    source = param.ClassSelector(class_=param.Parameterized, default=None, allow_None=True, doc="""
        Another NoticeStack whose notices this one shows and to which it
        sends actions and dismissals.""")

    items = param.List(default=[], constant=True, doc="""
        The notices shown, in order, as dicts with their ``id``, ``group``
        and ``dismissible`` flag besides the Notice fields. Set by
        ``show``, ``clear`` and dismissals.""")

    _bundle = DIST_PATH / "NoticeStack.bundle.js"

    _esm = "notice_stack.jsx"

    _rename = {"source": None, "groups": None}

    def __init__(self, **params):
        params.update({k: v for k, v in self._placement_sizing(params.get("placement", "attached")).items() if k not in params})
        params.setdefault("margin", 0)
        super().__init__(**params)
        self._entries: dict[str, _Entry] = {}
        self._dismissed: dict[str, str] = {}
        self._seq = 0
        self._action_callbacks: list[Callable[[str, dict[str, t.Any]], t.Any]] = []
        self._source_watcher = None
        self._sync_placement()
        self.param.watch(self._sync_placement, ["placement", "bottom"])
        self.param.watch(self._refresh, ["groups"])
        self.param.watch(self._collapse_if_fits, ["max_visible"])
        self.param.watch(self._follow_source, ["source"])
        self._follow_source()

    def show(
        self,
        id: str,
        notice: Notice | t.Mapping[str, t.Any],
        *,
        group: str = "environment",
        dismissible: bool = True,
        on_action: NoticeCallback | None = None,
        on_dismiss: NoticeCallback | None = None,
    ) -> None:
        """Show *notice* under *id* in *group*, replacing the notice shown under that id.

        A replaced notice keeps its place unless it moves to another group.
        ``on_action(payload)`` runs when one of its actions is clicked and
        ``on_dismiss(payload)`` when the person dismisses it; ``payload`` is
        the dict :meth:`on_action` describes. Notices that explain why the
        chat is held should pass ``dismissible=False`` and be cleared when
        that ends.
        """
        if self.source is not None:
            self.source.show(id, notice, group=group, dismissible=dismissible, on_action=on_action, on_dismiss=on_dismiss)
            return
        id = str(id)
        if group not in self.groups:
            raise ValueError(f"NoticeStack group must be one of {self.groups}, not {group!r}.")
        notice = Notice.coerce(notice)
        old = self._entries.get(id)
        seq = old.seq if old is not None and old.group == group else self._next_seq()
        entry = _Entry(id, group, notice, bool(dismissible), seq, on_action, on_dismiss)
        self._entries[id] = entry
        if self._dismissed.get(id) not in (None, entry.signature):
            del self._dismissed[id]
        self._refresh()

    def clear(self, id: str | None = None, *, group: str | None = None) -> None:
        """Remove the notice shown under *id*, every notice of *group*, or with neither, every notice.

        A cleared notice that is shown again appears even if it was dismissed before.
        """
        if self.source is not None:
            self.source.clear(id, group=group)
            return
        if id is not None:
            ids = [str(id)]
        elif group is not None:
            ids = [i for i, e in self._entries.items() if e.group == group]
        else:
            ids = list(self._entries)
        for i in ids:
            self._entries.pop(i, None)
            self._dismissed.pop(i, None)
        self._refresh()

    def get(self, id: str) -> Notice | None:
        """The notice shown under *id*, dismissed or not; None when there is none."""
        stack = self.source if self.source is not None else self
        entry = stack._entries.get(str(id))
        return entry.notice if entry is not None else None

    def __contains__(self, id: object) -> bool:
        stack = self.source if self.source is not None else self
        return str(id) in stack._entries

    def dismiss(self, id: str) -> None:
        """Hide the notice under *id* as the person's dismiss button does, until its content changes."""
        if self.source is not None:
            self.source.dismiss(id)
            return
        entry = self._entries.get(str(id))
        if entry is None or not entry.dismissible or not self._is_shown(entry):
            return
        self._dismissed[entry.id] = entry.signature
        self._refresh()
        payload = {"type": "dismiss", "id": entry.id, "group": entry.group}
        if entry.on_dismiss is not None:
            entry.on_dismiss(payload)
        for callback in list(self._action_callbacks):
            callback("dismiss", payload)

    def on_action(self, callback: Callable[[str, dict[str, t.Any]], t.Any]) -> None:
        """Call ``callback(kind, payload)`` for every ``"action"`` click and ``"dismiss"``.

        - ``"action"`` carries ``{"type": "action", "id", "group", "action": <index>, "label", "item": <index | None>}``.
        - ``"dismiss"`` carries ``{"type": "dismiss", "id", "group"}``.

        The notice's own ``on_action`` / ``on_dismiss`` run first.
        """
        stack = self.source if self.source is not None else self
        stack._action_callbacks.append(callback)

    @staticmethod
    def _placement_sizing(placement: str) -> dict[str, t.Any]:
        if placement == "detached":
            # A zero-sized anchor: a wider host would raise the min-width of the layouts around it.
            return {"sizing_mode": "fixed", "width": 0, "height": 0}
        return {"sizing_mode": "stretch_width", "width": None, "height": None}

    def _sync_placement(self, *events):
        names = {e.name for e in events}
        if "placement" in names:
            self.param.update(self._placement_sizing(self.placement))
        if self.placement == "attached" and "placement" not in names:
            return
        # Fixed on the host element itself: an ancestor with a transform or containment would anchor
        # a fixed element inside the component to that ancestor rather than to the viewport.
        floating = ("position", "left", "bottom", "z-index")
        styles = {k: v for k, v in self.styles.items() if k not in floating}
        if self.placement == "detached":
            styles.update({"position": "fixed", "left": "50%", "bottom": f"{self.bottom}px", "z-index": "1300"})
        self.styles = styles

    def _is_shown(self, entry: _Entry) -> bool:
        return self._dismissed.get(entry.id) != entry.signature and entry.group in self.groups

    def _collapse_if_fits(self, *_):
        if len(self.items) <= self.max_visible and self.expanded:
            self.expanded = False

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _ordered(self) -> list[_Entry]:
        rank = {g: i for i, g in enumerate(self.groups)}
        shown = [e for e in self._entries.values() if self._is_shown(e)]
        return sorted(shown, key=lambda e: (rank[e.group], e.seq))

    def _refresh(self, *_):
        if self.source is not None:
            return
        items = [
            {**e.notice.to_dict(), "id": e.id, "group": e.group, "dismissible": e.dismissible, "rev": e.rev}
            for e in self._ordered()
        ]
        with param.edit_constant(self):
            self.items = items
        self.visible = bool(items)
        self._collapse_if_fits()

    def _follow_source(self, *events):
        if events and (old := events[0].old) is not None and self._source_watcher is not None:
            old.param.unwatch(self._source_watcher)
            self._source_watcher = None
        if self.source is None:
            self._refresh()
            return
        stack = self.source
        while stack is not None:
            if stack is self:
                self.source = None
                raise ValueError("NoticeStack.source must not lead back to the stack itself.")
            stack = stack.source

        def mirror(*_):
            with param.edit_constant(self):
                self.items = list(self.source.items)
            self.visible = bool(self.items) and self._shown
            self._collapse_if_fits()

        self._shown = getattr(self, "_shown", True)
        self._source_watcher = self.source.param.watch(mirror, "items")
        mirror()

    def _set_shown(self, shown: bool) -> None:
        """Hide a following stack while its source is on screen, without dropping its notices."""
        self._shown = shown
        self.visible = bool(self.items) and shown

    def _handle_msg(self, msg: t.Any) -> None:
        if not isinstance(msg, dict):
            return
        stack = self.source if self.source is not None else self
        entry = stack._entries.get(msg.get("id")) if isinstance(msg.get("id"), str) else None
        # Ignore clicks on a row that was dismissed, hidden or replaced after the browser drew it.
        if entry is None or not stack._is_shown(entry) or msg.get("rev") != entry.rev:
            return
        kind = msg.get("type")
        if kind == "dismiss":
            stack.dismiss(entry.id)
        elif kind == "action":
            action_idx = msg.get("action")
            if not _valid_index(action_idx, len(entry.notice.actions)):
                return
            action = entry.notice.actions[action_idx]
            if action.details:
                return
            item_idx = msg.get("item")
            if action.menu:
                if not _valid_index(item_idx, len(action.menu)):
                    return
            elif item_idx is not None:
                return
            payload = {
                "type": "action", "id": entry.id, "group": entry.group,
                "action": action_idx, "label": action.label, "item": item_idx,
            }
            if entry.on_action is not None:
                entry.on_action(payload)
            for callback in list(stack._action_callbacks):
                callback("action", payload)


NoticeStack.param.source.class_ = NoticeStack

__all__ = ["NOTICE_GROUPS", "NoticeStack"]
