"""Unit tests for Snackbar."""

from types import SimpleNamespace

import panel as pn

from panel_agents import Snackbar


def test_snackbar_show_actions_escaping_and_hide():
    bar = Snackbar(duration=0, bottom=64)
    assert bar.__panel__() is bar._bar
    assert bar.visible is False
    assert bar._bar.visible is False
    assert bar._bar.styles["bottom"] == "64px"

    # Plain message without actions hides the actions row.
    bar.show("Copied")
    assert bar.visible is True
    assert bar._actions_row.objects == []
    assert bar._actions_row.visible is False

    # Close icon dismisses the bar.
    bar._close.param.trigger("clicks")
    assert bar.visible is False

    ran = []
    bar.show("Added **chart** <script>", actions=[("Open", lambda: ran.append("open")), ("Undo", lambda: ran.append("undo"))])
    assert bar.visible is True
    assert bar._bar.visible is True
    assert len(bar._actions_row.objects) == 2
    assert [b.label for b in bar._actions_row.objects] == ["Open", "Undo"]
    assert "<script>" not in bar._text.object

    # Triggering an action hides the bar and executes the callback.
    bar._actions_row.objects[1].param.trigger("clicks")
    assert bar.visible is False
    assert ran == ["undo"]

    # Mapping form works too, and bottom updates styles reactively.
    bar.bottom = 120
    assert bar._bar.styles["bottom"] == "120px"
    bar.show("Saved", actions={"View": lambda: ran.append("view")})
    assert bar.visible is True
    assert [b.label for b in bar._actions_row.objects] == ["View"]
    bar.hide()
    assert bar.visible is False


def test_snackbar_auto_hide_timer_lifecycle(monkeypatch):
    bar = Snackbar(duration=500)

    # Without an active server session, positive duration does not start a timer.
    monkeypatch.setattr(pn.state, "curdoc", SimpleNamespace(session_context=None))
    bar.show("No session")
    assert bar._timer is None

    # In a live session, show schedules a one-shot timer and replaces/stops prior ones.
    timers = []

    class FakeTimer:
        def __init__(self, fail_on_stop=False):
            self.stopped = False
            self.fail_on_stop = fail_on_stop

        def stop(self):
            self.stopped = True
            if self.fail_on_stop:
                raise RuntimeError("already closed")

    def fake_add_periodic(cb, *, period, count, start):
        timer = FakeTimer(fail_on_stop=len(timers) == 1)
        timers.append((timer, cb, period, count, start))
        return timer

    monkeypatch.setattr(pn.state, "curdoc", SimpleNamespace(session_context=object()))
    monkeypatch.setattr(pn.state, "add_periodic_callback", fake_add_periodic)

    bar.show("First")
    assert len(timers) == 1
    first_timer, cb, period, count, start = timers[0]
    assert (cb, period, count, start) == (bar.hide, 500, 1, True)
    assert bar._timer is first_timer

    bar.show("Second", duration=250)
    assert first_timer.stopped is True
    assert len(timers) == 2
    second_timer = timers[1][0]
    assert timers[1][2] == 250
    assert bar._timer is second_timer

    # Errors from stopping a stale timer are ignored and the timer reference is cleared.
    bar.hide()
    assert second_timer.stopped is True
    assert bar._timer is None
