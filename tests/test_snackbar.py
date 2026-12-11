"""Unit tests for Snackbar."""

from panel_agents import Snackbar


def test_snackbar_show_actions_escaping_and_hide():
    bar = Snackbar(duration=0, bottom=64)
    assert bar.visible is False
    assert bar._bar.visible is False
    assert bar._bar.styles["bottom"] == "64px"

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
