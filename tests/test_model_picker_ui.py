import re

import pytest

pytest.importorskip("playwright")
pytest.importorskip("pydantic_ai")

from panel.io.state import state as pn_state
from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect
from pydantic_ai import Agent
from pydantic_ai.models.function import FunctionModel

from panel_agents import AgentDrawer, ModelChoice, ModelPicker
from panel_agents.adapters.pydantic_ai import AgentRunner

pytestmark = pytest.mark.ui


@pytest.fixture(autouse=True)
def cleanup_servers():
    try:
        yield
    finally:
        pn_state.reset()


def answering(name):
    async def stream(messages, info):
        yield f"Answered by {name}."

    return FunctionModel(stream_function=stream, model_name=name)


MODELS = {"alpha-model": answering("alpha-model"), "beta-model": answering("beta-model")}


def drawer(models, remember=None, layout="chat"):
    runner = AgentRunner(Agent(MODELS["alpha-model"]))
    choices = [
        ModelChoice(name, label=name.split("-")[0].title(), model=MODELS[name]) if name in MODELS else name
        for name in models
    ]
    return AgentDrawer(runner, open=True, chat_params={"models": choices, "remember_model": remember, "layout": layout})


def send(page, text):
    box = page.get_by_placeholder("Ask the agent…")
    box.fill(text)
    box.press("Enter")


def test_one_model_is_named_without_a_menu(page):
    serve_component(page, drawer(["alpha-model"]))
    label = page.locator(".pa-model-fixed")
    expect(label).to_be_visible()
    expect(label).to_have_text("Model: Alpha")
    expect(label).to_have_attribute("role", "note")
    expect(label).to_have_attribute("aria-label", "Model: Alpha, alpha-model")
    # The id is a tooltip that keyboard and screen reader users reach too.
    tip = page.locator(".pa-model-tip")
    expect(tip).to_have_attribute("role", "tooltip")
    expect(label).to_have_attribute("aria-describedby", tip.get_attribute("id"))
    expect(tip).to_be_hidden()
    expect(tip).to_have_text("alpha-model")
    label.focus()
    expect(tip).to_be_visible()
    label.press("Escape")
    expect(tip).to_be_hidden()
    label.blur()
    label.hover()
    expect(tip).to_be_visible()
    expect(page.get_by_role("button", name=re.compile("^Model"))).to_have_count(0)
    send(page, "Hi")
    expect(page.get_by_text("Answered by alpha-model.")).to_be_visible()


def test_an_unusable_single_model_looks_unavailable_and_says_why(page):
    serve_component(page, drawer(["bogus:model"]))
    label = page.locator(".pa-model-fixed")
    expect(label).to_have_text("Model: bogus:model unavailable")
    expect(label).to_have_class(re.compile(r"\bpa-model-unavailable\b"))
    label.focus()
    tip = page.locator(".pa-model-tip")
    expect(tip).to_be_visible()
    expect(tip).to_have_text("Unavailable: Unknown model: bogus:model")
    expect(label).to_have_attribute(
        "aria-label", "Model: bogus:model unavailable, Unavailable: Unknown model: bogus:model"
    )
    expect(label).to_have_attribute("aria-describedby", tip.get_attribute("id"))


def test_the_focus_stays_when_the_menu_turns_into_the_label(page):
    component = drawer(["alpha-model", "beta-model"])
    serve_component(page, component)
    button = page.get_by_role("button", name="Model: Alpha")
    button.focus()
    component.chat.models = component.chat.models[:1]
    label = page.locator(".pa-model-fixed")
    expect(label).to_be_focused()
    component.chat.models = [*component.chat.models, ModelChoice("beta-model", label="Beta", model=MODELS["beta-model"])]
    expect(page.get_by_role("button", name="Model: Alpha")).to_be_focused()


def test_the_label_turns_into_a_menu_when_models_are_added(page):
    component = drawer(["alpha-model"])
    serve_component(page, component)
    expect(page.locator(".pa-model-fixed")).to_be_visible()
    component.chat.models = [*component.chat.models, ModelChoice("beta-model", label="Beta", model=MODELS["beta-model"])]
    expect(page.get_by_role("button", name="Model: Alpha")).to_be_visible()
    expect(page.locator(".pa-model-fixed")).to_be_hidden()
    component.chat.models = []
    expect(page.get_by_role("button", name="Model: Alpha")).to_be_hidden()
    expect(page.locator(".pa-model-fixed")).to_be_hidden()


@pytest.mark.parametrize("layout", ["chat", "document"])
def test_a_picked_model_answers_the_next_request_and_shows_in_the_trace(page, layout):
    component = drawer(["alpha-model", "beta-model"], layout=layout)
    serve_component(page, component)
    picker = page.get_by_role("button", name="Model: Alpha")
    expect(picker).to_have_text("Alpha")
    send(page, "First")
    expect(page.get_by_text("Answered by alpha-model.")).to_be_visible()

    picker.click()
    page.get_by_role("listbox", name="Model").get_by_role("option", name="Beta").click()
    picker = page.get_by_role("button", name="Model: Beta")
    expect(picker).to_have_text("Beta")
    wait_until(lambda: component.runner.model is MODELS["beta-model"], page)
    send(page, "Second")
    expect(page.get_by_text("Answered by beta-model.")).to_be_visible()
    assert [run.models for run in component.state.runs.values()] == [["alpha-model"], ["beta-model"]]

    expect(page.get_by_text("Details", exact=True)).to_have_count(2, timeout=15000)
    page.get_by_text("Details", exact=True).last.click()
    dialog = page.get_by_role("dialog")
    expect(dialog.get_by_text("beta-model").first).to_be_visible()
    expect(dialog.get_by_text("alpha-model")).to_have_count(0)


def test_the_browser_remembers_the_picked_model(page):
    sessions = []

    def app():
        sessions.append(drawer(["alpha-model", "beta-model"], remember="pa-test-model"))
        return sessions[-1]

    serve_component(page, app)
    page.get_by_role("button", name="Model: Alpha").click()
    page.get_by_role("option", name="Beta").click()
    wait_until(lambda: page.evaluate("() => localStorage.getItem('pa-test-model')") == "beta-model", page)

    page.reload()
    expect(page.get_by_role("button", name="Model: Beta")).to_be_visible()
    send(page, "Hi")
    expect(page.get_by_text("Answered by beta-model.")).to_be_visible()
    assert len(sessions) == 2 and sessions[-1].runner.model is MODELS["beta-model"]

    page.evaluate("() => localStorage.setItem('pa-test-model', 'removed-model')")
    page.reload()
    expect(page.get_by_role("button", name="Model: Alpha")).to_be_visible()


def test_unavailable_models_show_why_and_cannot_be_picked(page):
    component = drawer(["alpha-model", "bogus:model", "beta-model"])
    serve_component(page, component)
    page.get_by_role("button", name="Model: Alpha").click()
    listbox = page.get_by_role("listbox", name="Model")
    broken = listbox.get_by_role("option", name=re.compile("^bogus:model"))
    expect(broken).to_have_attribute("aria-disabled", "true")
    expect(broken.get_by_text("Unavailable: Unknown model: bogus:model")).to_be_visible()
    broken.click(force=True)
    expect(listbox).to_be_visible()
    assert component.chat.model_picker.value == "alpha-model"

    page.keyboard.press("ArrowDown")
    page.keyboard.press("Enter")
    expect(page.get_by_role("button", name="Model: Beta")).to_be_focused()
    expect(listbox).to_be_hidden()
    wait_until(lambda: component.runner.model is MODELS["beta-model"], page)


def test_the_keyboard_opens_and_picks_from_the_list(page):
    component = drawer(["alpha-model", "bogus:model", "beta-model"])
    serve_component(page, component)
    button = page.get_by_role("button", name="Model: Alpha")
    button.focus()
    page.keyboard.press("Enter")
    listbox = page.get_by_role("listbox", name="Model")
    expect(listbox).to_be_visible()
    page.keyboard.press("End")
    expect(listbox.get_by_role("option", name="Beta")).to_be_focused()
    page.keyboard.press("Home")
    expect(listbox.get_by_role("option", name="Alpha")).to_be_focused()
    page.keyboard.press("Escape")
    expect(listbox).to_be_hidden()
    expect(button).to_be_focused()
    page.keyboard.press(" ")
    page.keyboard.press("End")
    page.keyboard.press("Enter")
    expect(page.get_by_role("button", name="Model: Beta")).to_be_focused()
    wait_until(lambda: component.runner.model is MODELS["beta-model"], page)
    assert component.state.runs == {}


COMPOSER_GAPS = """
() => {
  const deep = (root) => [...root.querySelectorAll('*')].flatMap(e => [e, ...(e.shadowRoot ? deep(e.shadowRoot) : [])]);
  const all = deep(document);
  const box = all.find(e => e.classList.contains('MuiInputBase-root')).getBoundingClientRect();
  const content = (el) => {
    const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    return {
      left: r.left + parseFloat(s.paddingLeft), top: r.top + parseFloat(s.paddingTop),
      bottom: r.bottom - parseFloat(s.paddingBottom),
    };
  };
  const text = content(all.find(e => e.tagName === 'TEXTAREA' && e.offsetHeight));
  const picker = all.find(e => (e.classList.contains('pa-model-button') || e.classList.contains('pa-model-fixed')) && e.offsetHeight);
  // The pill's outline, not its padded text, lines up with the text above it.
  const outline = (el) => { const r = el.getBoundingClientRect(); return { left: r.left, top: r.top, bottom: r.bottom }; };
  const last = picker ? (picker.classList.contains('pa-pill') ? outline(picker) : content(picker)) : text;
  return [text.top - box.top, box.bottom - last.bottom, last.top - text.bottom, last.left - text.left];
}
"""


@pytest.mark.parametrize("models", [["alpha-model"], ["alpha-model", "beta-model"]], ids=["one", "two"])
@pytest.mark.parametrize("text", ["", "First line\nSecond line"], ids=["empty", "multiline"])
def test_the_input_is_padded_evenly_above_and_below(page, models, text):
    serve_component(page, drawer(models))
    box = page.get_by_placeholder("Ask the agent…")
    box.fill(text)
    if len(models) > 1:
        expect(page.get_by_role("button", name="Model: Alpha")).to_be_visible()
    else:
        expect(page.locator(".pa-model-fixed")).to_be_visible()

    def grounded():
        top, bottom, *_ = page.evaluate(COMPOSER_GAPS)
        return top >= 14 and 6 <= bottom <= 10 and bottom < top

    wait_until(grounded, page)


@pytest.mark.parametrize("models", [["alpha-model"], ["alpha-model", "beta-model"]], ids=["one", "two"])
def test_the_model_sits_right_under_the_text(page, models):
    serve_component(page, drawer(models))
    expect(page.locator(".pa-model-fixed" if len(models) == 1 else ".pa-model-button")).to_be_visible()

    def tucked():
        *_, gap, indent = page.evaluate(COMPOSER_GAPS)
        return 8 <= gap <= 16 and abs(indent) <= 1

    wait_until(tucked, page)


def test_model_menu_opens_above_the_composer(page):
    serve_component(page, drawer(["alpha-model", "beta-model"]))
    page.get_by_role("button", name="Model: Alpha").click()
    listbox = page.get_by_role("listbox", name="Model")
    expect(listbox).to_be_visible()
    menu = listbox.bounding_box()
    composer = page.locator(".MuiOutlinedInput-root").bounding_box()
    assert menu["y"] + menu["height"] <= composer["y"]


def picker_drawer(models, actions=()):
    runner = AgentRunner(Agent(MODELS["alpha-model"]))
    return AgentDrawer(runner, open=True, chat_params={"models": models, "model_actions": list(actions)})


# Composites the element's translucent backgrounds, and then its colour, over the first opaque one.
CONTRAST = """
(el) => {
  const ctx = document.createElement('canvas').getContext('2d');
  const paint = (colors) => {
    ctx.clearRect(0, 0, 1, 1);
    for (const c of colors) { ctx.fillStyle = c; ctx.fillRect(0, 0, 1, 1); }
    return [...ctx.getImageData(0, 0, 1, 1).data.slice(0, 3)];
  };
  const lum = (rgb) => {
    const [r, g, b] = rgb.map(v => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const layers = [];
  let node = el;
  while (node) {
    const bg = getComputedStyle(node).backgroundColor;
    if (bg !== 'transparent' && bg !== 'rgba(0, 0, 0, 0)') {
      layers.unshift(bg);
      if (paint([bg]) && ctx.getImageData(0, 0, 1, 1).data[3] === 255) { break; }
    }
    node = node.parentElement || node.getRootNode().host;
  }
  const base = ['#fff', ...layers];
  const [a, b] = [lum(paint([...base, getComputedStyle(el).color])), lum(paint(base))].sort((x, y) => y - x);
  return (a + 0.05) / (b + 0.05);
}
"""


@pytest.mark.parametrize("theme", ["default", "dark"])
def test_the_pill_menu_lists_ids_tags_blocked_models_and_actions(page, theme, monkeypatch):
    import panel as pn
    monkeypatch.setattr(pn.config, "theme", theme)
    clicked = []
    models = [
        ModelChoice("alpha-model", label="Alpha", tag="project default", model=MODELS["alpha-model"]),
        "bogus:model",
        ModelChoice("beta-model", label="Beta", description="Cheaper", model=MODELS["beta-model"]),
    ]
    actions = [
        {"label": "Manage models in Admin", "icon": "tune", "on_click": lambda: clicked.append(True)},
        {"label": "Docs", "href": "#models"},
    ]
    serve_component(page, picker_drawer(models, actions))
    button = page.get_by_role("button", name="Model: Alpha")
    expect(button).to_have_class(re.compile(r"\bpa-pill\b"))
    expect(button.locator(".pa-model-lead svg")).to_have_count(1)
    height = button.bounding_box()["height"]
    assert 26 <= height <= 32

    button.click()
    listbox = page.get_by_role("listbox", name="Model")
    alpha = listbox.get_by_role("option", name=re.compile("^Alpha"))
    expect(alpha).to_have_attribute("aria-selected", "true")
    expect(alpha).to_contain_text("alpha-model · project default")
    expect(alpha.locator(".pa-model-lead svg")).to_have_count(1)
    expect(listbox.get_by_role("option", name=re.compile("^Beta"))).to_contain_text("Cheaper")
    broken = listbox.get_by_role("option", name=re.compile("^bogus:model"))
    expect(broken).to_have_attribute("aria-disabled", "true")
    expect(broken.locator(".pa-model-lead svg")).to_have_count(1)
    reason = broken.locator(".pa-model-reason")
    expect(reason).to_have_text("Unavailable: Unknown model: bogus:model")
    assert reason.evaluate(CONTRAST) >= 4.5
    group = page.get_by_role("group", name="Model actions")
    expect(page.locator(".pa-model-divider")).to_be_visible()
    expect(group.get_by_role("link", name="Docs")).to_have_attribute("href", "#models")

    # Arrow keys skip the blocked model and run on into the actions; Enter runs one.
    expect(alpha).to_be_focused()
    page.keyboard.press("ArrowDown")
    expect(listbox.get_by_role("option", name=re.compile("^Beta"))).to_be_focused()
    page.keyboard.press("ArrowDown")
    manage = group.get_by_role("button", name="Manage models in Admin")
    expect(manage).to_be_focused()
    page.keyboard.press("Enter")
    wait_until(lambda: clicked == [True], page)
    expect(listbox).to_be_hidden()
    expect(button).to_be_focused()
    page.keyboard.press("Enter")
    page.keyboard.press("End")
    expect(group.get_by_role("link", name="Docs")).to_be_focused()
    page.keyboard.press("Home")
    expect(alpha).to_be_focused()
    page.keyboard.press("Escape")
    expect(listbox).to_be_hidden()


def test_a_single_model_with_actions_keeps_its_menu(page):
    alpha = ModelChoice("alpha-model", label="Alpha", model=MODELS["alpha-model"])
    serve_component(page, picker_drawer([alpha], [{"label": "Manage models", "href": "#admin"}]))
    page.get_by_role("button", name="Model: Alpha").click()
    expect(page.get_by_role("option", name=re.compile("^Alpha"))).to_be_visible()
    expect(page.locator(".pa-model-fixed")).to_be_hidden()


def test_the_compact_form_stays_available(page):
    runner = AgentRunner(Agent(MODELS["alpha-model"]))
    models = [ModelChoice(name, label=name.split("-")[0].title(), model=model) for name, model in MODELS.items()]
    serve_component(page, ModelPicker(runner=runner, models=models, variant="compact"))
    button = page.get_by_role("button", name="Model: Alpha")
    expect(button).to_be_visible()
    expect(button).not_to_have_class(re.compile(r"\bpa-pill\b"))
    expect(button.locator(".pa-model-lead svg")).to_have_count(0)


def test_icons_and_links_from_the_host_cannot_run_script(page):
    evil = (
        '<svg xmlns="http://www.w3.org/2000/svg" onload="window.pwned = 1" viewBox="0 0 24 24">'
        '<script>window.pwned = 2</script><foreignObject><img src="x" onerror="window.pwned = 3"/></foreignObject>'
        '<path d="M0 0h24v24H0z" onclick="window.pwned = 4"/></svg>'
    )
    models = [
        ModelChoice("alpha-model", label="Alpha", icon=evil, model=MODELS["alpha-model"]),
        ModelChoice("beta-model", label="Beta", model=MODELS["beta-model"]),
    ]
    actions = [{"label": "Bad", "icon": evil, "href": "javascript:window.pwned = 5"}, {"label": "Docs", "href": "#docs"}]
    serve_component(page, picker_drawer(models, actions))
    button = page.get_by_role("button", name="Model: Alpha")
    expect(button.locator(".pa-model-lead svg path")).to_have_count(1)
    assert button.locator(".pa-model-lead svg").evaluate(
        "svg => [svg, ...svg.querySelectorAll('*')].some(n => [...n.attributes].some(a => a.name.startsWith('on')))"
        " || svg.querySelector('script, foreignObject') !== null"
    ) is False
    button.click()
    group = page.get_by_role("group", name="Model actions")
    bad = group.get_by_role("button", name="Bad")
    expect(bad).to_be_visible()
    bad.click()
    expect(page.get_by_role("listbox", name="Model")).to_be_hidden()
    assert page.evaluate("window.pwned") is None


def test_clicking_a_link_action_closes_the_menu(page):
    alpha = ModelChoice("alpha-model", label="Alpha", model=MODELS["alpha-model"])
    serve_component(page, picker_drawer([alpha], [{"label": "Docs", "href": "#docs"}]))
    page.get_by_role("button", name="Model: Alpha").click()
    listbox = page.get_by_role("listbox", name="Model")
    expect(listbox).to_be_visible()
    page.get_by_role("group", name="Model actions").get_by_role("link", name="Docs").click()
    expect(listbox).to_be_hidden()
    wait_until(lambda: page.evaluate("location.hash") == "#docs", page)


@pytest.mark.parametrize("primary", [None, "#0E7C86", "#7B1FA2"], ids=["pmui", "teal", "purple"])
@pytest.mark.parametrize("theme", ["default", "dark"])
def test_the_pill_is_tinted_with_the_theme_primary_and_its_menu_hangs_under_it(page, theme, primary, monkeypatch):
    import panel as pn
    import panel_material_ui as pmui
    monkeypatch.setattr(pn.config, "theme", theme)
    runner = AgentRunner(Agent(MODELS["alpha-model"]))
    picker = ModelPicker(runner=runner, models=[
        ModelChoice("alpha-model", label="Alpha", model=MODELS["alpha-model"]),
        ModelChoice("beta-model", label="Beta", model=MODELS["beta-model"]),
        ModelChoice("bogus:model", label="Bogus"),
    ])
    config = {"palette": {"primary": {"main": primary}}} if primary else {}
    layout = pmui.Row(pn.Spacer(width=400), picker, theme_config=config)
    serve_component(page, layout)
    button = page.get_by_role("button", name="Model: Alpha")
    # The primary colour the theme gives the picker, so a hardcoded colour would not match it.
    tint = button.evaluate(
        "(el) => getComputedStyle(el).getPropertyValue('--mui-palette-primary-mainChannel').trim()"
    )
    if primary:
        assert tint == " ".join(str(int(primary[i:i + 2], 16)) for i in (1, 3, 5))
    style = button.evaluate("(el) => { const s = getComputedStyle(el); return [s.color, s.backgroundColor, s.borderTopWidth, s.fontSize]; }")
    assert style[1].startswith(f"rgba({tint.replace(' ', ', ')}, 0.")
    assert style[2] == "0px"
    assert style[3] == "13px"
    # The text follows the primary but must stay readable on its own tint, dark primaries in dark mode included.
    assert button.evaluate(CONTRAST) >= 4.5
    color = button.locator(".pa-model-lead svg").evaluate("(svg) => getComputedStyle(svg).color")
    assert color == style[0]

    button.click()
    listbox = page.get_by_role("listbox", name="Model")
    expect(listbox).to_be_visible()
    pill, menu = button.bounding_box(), page.locator(".pa-model-popup").bounding_box()
    assert 0 <= menu["y"] - (pill["y"] + pill["height"]) <= 8
    assert abs((menu["x"] + menu["width"]) - (pill["x"] + pill["width"])) <= 1
    assert 320 <= menu["width"] <= 360
    alpha = listbox.get_by_role("option", name=re.compile("^Alpha"))
    assert alpha.evaluate("(el) => getComputedStyle(el).backgroundColor").startswith(f"rgba({tint.replace(' ', ', ')}, 0.")
    check = alpha.locator(".pa-model-lead")
    assert check.evaluate("(el) => getComputedStyle(el).color") == color
    assert check.evaluate(CONTRAST) >= 3
    sizes = alpha.evaluate("(el) => [...el.querySelectorAll('.pa-model-text > span')].map(s => getComputedStyle(s).fontSize)")
    assert sizes == ["14px", "12px"]
    bogus = listbox.get_by_role("option", name=re.compile("^Bogus"))
    expect(bogus.locator(".pa-model-secondary")).to_have_count(0)
    reason = bogus.locator(".pa-model-reason")
    expect(reason).to_have_attribute("title", "bogus:model · Unavailable: Unknown model: bogus:model")
    assert reason.evaluate("(el) => getComputedStyle(el).whiteSpace") == "nowrap"


# The element painted at the centre of the given element, looked up through every shadow root on the way.
ON_TOP = """
(el) => {
  const r = el.getBoundingClientRect();
  const [x, y] = [r.left + r.width / 2, r.top + r.height / 2];
  let hit = document.elementFromPoint(x, y);
  while (hit && hit.shadowRoot) {
    const inner = hit.shadowRoot.elementFromPoint(x, y);
    if (!inner || inner === hit) { break; }
    hit = inner;
  }
  return el === hit || el.contains(hit);
}
"""


def covered_picker(picker, header_styles):
    """The picker in a header that is its own stacking context, under a later, higher one it opens over."""
    import panel as pn
    import panel_material_ui as pmui
    header = pmui.Row(pn.Spacer(width=400), picker, styles=header_styles)
    content = pn.pane.HTML(
        "<p>Which genes with high expression are shared across the clusters?</p>",
        sizing_mode="stretch_width", height=2000,
        styles={"position": "relative", "z-index": "2", "background": "rgb(200, 30, 30)"},
    )
    return pmui.Column(header, content, sizing_mode="stretch_width")


@pytest.mark.parametrize("header_styles", [
    {"position": "relative", "z-index": "1"},
    {"transform": "translateZ(0)", "isolation": "isolate"},
], ids=["z-index", "transform"])
def test_the_menu_paints_over_later_content_in_a_higher_stacking_context(page, header_styles):
    picker = ModelPicker(models=["alpha-model", "beta-model"], actions=[{"label": "Manage models in Admin", "href": "#admin"}])
    serve_component(page, covered_picker(picker, header_styles))
    button = page.get_by_role("button", name="Model: alpha-model")
    button.click()
    listbox = page.get_by_role("listbox", name="Model")
    expect(listbox).to_be_visible()
    for item in [*listbox.get_by_role("option").all(), page.get_by_role("link", name="Manage models in Admin")]:
        assert item.evaluate(ON_TOP)
    pill, menu = button.bounding_box(), page.locator(".pa-model-popup").bounding_box()
    assert 0 <= menu["y"] - (pill["y"] + pill["height"]) <= 8

    page.keyboard.press("ArrowDown")
    expect(listbox.get_by_role("option", name=re.compile("^beta-model"))).to_be_focused()
    page.keyboard.press("Escape")
    expect(listbox).to_be_hidden()
    expect(button).to_be_focused()

    button.click()
    expect(listbox).to_be_visible()
    page.mouse.click(5, 300)
    expect(listbox).to_be_hidden()


def test_the_open_menu_follows_its_button_as_the_page_scrolls(page):
    picker = ModelPicker(models=["alpha-model", "beta-model"])
    serve_component(page, covered_picker(picker, {"position": "relative", "z-index": "1"}))
    button = page.get_by_role("button", name="Model: alpha-model")
    button.click()
    popup = page.locator(".pa-model-popup")
    expect(popup).to_be_visible()
    page.mouse.wheel(0, 30)

    def hangs_under_button():
        pill, menu = button.bounding_box(), popup.bounding_box()
        return pill["y"] < 0 and 0 <= menu["y"] - (pill["y"] + pill["height"]) <= 8

    wait_until(lambda: page.evaluate("window.scrollY") > 0 and hangs_under_button(), page)


def test_the_tooltip_paints_over_later_content_in_a_higher_stacking_context(page):
    picker = ModelPicker(models=[ModelChoice("alpha-model", label="Alpha", description="Fast and cheap")])
    serve_component(page, covered_picker(picker, {"position": "relative", "z-index": "1"}))
    label = page.locator(".pa-model-fixed")
    label.focus()
    tip = page.locator(".pa-model-tip")
    expect(tip).to_be_visible()
    label_box, box = label.bounding_box(), tip.bounding_box()
    assert 0 <= box["y"] - (label_box["y"] + label_box["height"]) <= 8
    # The tooltip lets the pointer through, so it takes it for the check of what is painted under it.
    tip.evaluate("(el) => { el.style.pointerEvents = 'auto' }")
    assert tip.evaluate(ON_TOP)


def test_the_open_menu_closes_when_its_button_is_hidden(page):
    picker = ModelPicker(models=["alpha-model", "beta-model"])
    serve_component(page, covered_picker(picker, {"position": "relative", "z-index": "1"}))
    button = page.locator(".pa-model-button")
    button.click()
    popup = page.locator(".pa-model-popup")
    expect(popup).to_be_visible()
    button.evaluate("(el) => { el.getRootNode().host.style.display = 'none' }")
    expect(popup).to_be_hidden()
    expect(button).to_have_attribute("aria-expanded", "false")


# Scrolls the nearest scroller around the element, looked up through every shadow root on the way.
SCROLL_BY = """
(el, dy) => {
  let at = el;
  while (at) {
    const root = at.getRootNode();
    at = at.parentElement || (root !== at ? root.host : null);
    if (at && /auto|scroll/.test(getComputedStyle(at).overflowY)) { at.scrollTop += dy; return; }
  }
}
"""


def test_the_open_menu_closes_when_its_button_scrolls_out_of_its_scroller(page):
    import panel as pn
    import panel_material_ui as pmui
    picker = ModelPicker(models=["alpha-model", "beta-model"], variant="pill")
    scroller = pn.Column(picker, pn.Spacer(height=2000), height=300, width=400, scroll=True)
    serve_component(page, pmui.Column(pn.Spacer(height=100), scroller))
    button = page.locator(".pa-model-button")
    button.click()
    popup = page.locator(".pa-model-popup")
    expect(popup).to_be_visible()
    start = button.bounding_box()["y"]
    button.evaluate(SCROLL_BY, 10)

    def hangs_under_button():
        pill, menu = button.bounding_box(), popup.bounding_box()
        return pill["y"] < start and 0 <= menu["y"] - (pill["y"] + pill["height"]) <= 8

    wait_until(hangs_under_button, page)
    button.evaluate(SCROLL_BY, 500)
    expect(popup).to_be_hidden()
    expect(button).to_have_attribute("aria-expanded", "false")
