"""
A picker of the model an agent runs its next request with.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import param
from panel.custom import JSComponent
from panel.viewable import Viewer


@dataclass(frozen=True)
class ModelChoice:
    """
    A model a person may pick for the agent's next request.

    ``id`` names the model the way the runner's framework does, e.g. a
    pydantic-ai model string such as ``"openai:gpt-5"``. ``model``
    optionally holds a ready-made model object the runner uses instead of
    the id, e.g. one with a custom provider; the id then only identifies
    the choice. ``description`` is a short hint, e.g. about cost or speed.
    ``tag`` is a short note shown beside the id, e.g. ``"project
    default"``, and ``icon`` the model's or provider's icon: SVG markup,
    an image URL or a Material icon name. SVG markup is stripped of
    scripts, event handlers and foreign content before it is shown. A
    Material icon name needs the Material Icons font, which
    panel-material-ui loads once one of its components is on the page.
    """

    id: str
    label: str | None = None
    description: str | None = None
    model: Any = None
    tag: str | None = None
    icon: str | None = None

    @property
    def name(self) -> str:
        return self.label or self.id

    @property
    def target(self) -> Any:
        """What the runner is given: the model object if there is one, else the id."""
        return self.model if self.model is not None else self.id

    @classmethod
    def coerce(cls, spec: ModelChoice | str | dict[str, Any]) -> ModelChoice:
        """Make a ModelChoice from a model id, a dict of its fields or a ModelChoice."""
        if isinstance(spec, ModelChoice):
            return spec
        if isinstance(spec, str):
            return cls(spec)
        if isinstance(spec, dict):
            return cls(**spec)
        raise TypeError(f"A model choice is a model id, a dict or a ModelChoice, not {type(spec).__name__}.")


def _safe_href(href: str) -> bool:
    """Whether a link is relative or an http(s) or mailto URL, so following it never runs script."""
    scheme, sep, _ = href.strip().partition(":")
    if not sep or any(c in scheme for c in "/?#"):
        return True
    return scheme.lower() in ("http", "https", "mailto")


_MENU_ESM = """
const CARET = '<svg class="pa-model-caret" viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" focusable="false">'
  + '<path fill="currentColor" d="M7 10l5 5 5-5z"/></svg>'

const WARNING = '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true" focusable="false">'
  + '<path fill="currentColor" d="M1 21h22L12 2 1 21zm12-3h-2v-2h2v2zm0-4h-2v-4h2v4z"/></svg>'

const CHECK = '<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true" focusable="false">'
  + '<path fill="currentColor" d="M9 16.17 4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"/></svg>'

const BLOCKED = '<svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true" focusable="false">'
  + '<path fill="currentColor" d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zM4 12c0-4.42 3.58-8 8-8 1.85 0 3.55.63 4.9 1.69L5.69'
  + ' 16.9A7.902 7.902 0 0 1 4 12zm8 8c-1.85 0-3.55-.63-4.9-1.69L18.31 7.1A7.902 7.902 0 0 1 20 12c0 4.42-3.58 8-8 8z"/></svg>'

const MODEL = '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" focusable="false">'
  + '<path fill="currentColor" d="M11.99 2C6.47 2 2 6.48 2 12s4.47 10 9.99 10C17.52 22 22 17.52 22 12S17.52 2 11.99 2zm6.93 6h-2.95'
  + 'a15.65 15.65 0 0 0-1.38-3.56A8.03 8.03 0 0 1 18.92 8zM12 4.04c.83 1.2 1.48 2.53 1.91 3.96h-3.82c.43-1.43 1.08-2.76 1.91-3.96z'
  + 'M4.26 14C4.1 13.36 4 12.69 4 12s.1-1.36.26-2h3.38c-.08.66-.14 1.32-.14 2s.06 1.34.14 2H4.26zm.82 2h2.95c.32 1.25.78 2.45 1.38'
  + ' 3.56A7.99 7.99 0 0 1 5.08 16zm2.95-8H5.08a7.99 7.99 0 0 1 4.33-3.56A15.65 15.65 0 0 0 8.03 8zM12 19.96c-.83-1.2-1.48-2.53-1.91'
  + '-3.96h3.82c-.43 1.43-1.08 2.76-1.91 3.96zM14.34 14H9.66c-.09-.66-.16-1.32-.16-2s.07-1.35.16-2h4.68c.09.65.16 1.32.16 2s-.07'
  + ' 1.34-.16 2zm.25 5.56c.6-1.11 1.06-2.31 1.38-3.56h2.95a8.03 8.03 0 0 1-4.33 3.56zM16.36 14c.08-.66.14-1.32.14-2s-.06-1.34-.14'
  + '-2h3.38c.16.64.26 1.31.26 2s-.1 1.36-.26 2h-3.38z"/></svg>'

const SVG_NS = "http://www.w3.org/2000/svg"
const UNSAFE_SVG = ["script", "foreignObject", "iframe", "use", "a", "animate", "set", "animateTransform", "animateMotion"]

// Host-supplied markup must never run script, so only inert SVG elements and attributes are kept.
const safeSvg = (markup) => {
  const doc = new DOMParser().parseFromString(markup, "image/svg+xml")
  const root = doc.documentElement
  if (!root || root.namespaceURI !== SVG_NS || root.localName !== "svg") { return null }
  for (const node of [root, ...root.querySelectorAll("*")]) {
    if (node !== root && !root.contains(node)) { continue }
    if (node.namespaceURI !== SVG_NS || UNSAFE_SVG.includes(node.localName)) {
      node.remove()
      continue
    }
    for (const attr of [...node.attributes]) {
      const name = attr.name.toLowerCase()
      const value = attr.value.replace(/\\s/g, "").toLowerCase()
      if (name.startsWith("on") || ((name === "href" || name.endsWith(":href")) && !value.startsWith("#"))
          || value.includes("javascript:")) {
        node.removeAttribute(attr.name)
      }
    }
  }
  return document.importNode(root, true)
}

const SAFE_HREF = /^(https?:|mailto:|[/.?#]|[^:/?#]*([/?#]|$))/i

// An icon is SVG markup, an image URL or the name of a Material icon.
const icon = (spec, fallback, size = 16) => {
  const box = document.createElement("span")
  box.className = "pa-model-icon"
  box.setAttribute("aria-hidden", "true")
  if (!spec) {
    if (fallback) { box.insertAdjacentHTML("beforeend", fallback) }
  } else if (spec.trim().startsWith("<svg")) {
    const svg = safeSvg(spec.trim())
    if (svg) { box.append(svg) }
  } else if (["data:", "http:", "https:", "/", "."].some(p => spec.startsWith(p))) {
    const img = document.createElement("img")
    img.src = spec
    img.alt = ""
    img.width = img.height = size
    box.append(img)
  } else {
    box.classList.add("pa-model-ligature")
    box.style.fontSize = `${size}px`
    box.textContent = spec
  }
  return box
}

const composerBox = (el) => {
  let node = el
  while (node) {
    if (node.classList && (node.classList.contains("MuiOutlinedInput-root") || node.classList.contains("MuiInputBase-root"))) {
      return node
    }
    const root = node.getRootNode && node.getRootNode()
    node = node.parentElement || (root && root !== node ? root.host : null)
  }
  return null
}

// Popovers render in the top layer, above every stacking context and transformed ancestor on the page,
// while staying in the shadow root, so they keep its styles, the theme's variables and its event handling.
const TOP_LAYER = typeof HTMLElement.prototype.showPopover === "function"

const raise = (node) => { if (TOP_LAYER) { node.popover = "manual" } }

const show = (node) => {
  node.hidden = false
  if (TOP_LAYER && node.isConnected && !node.matches(":popover-open")) { node.showPopover() }
}

const hide = (node) => {
  if (TOP_LAYER && node.matches(":popover-open")) { node.hidePopover() }
  node.hidden = true
}

// The ancestors that clip a node, across shadow roots, short of the page itself.
const clippers = (node) => {
  const found = []
  let at = node
  while (at) {
    const root = at.getRootNode && at.getRootNode()
    at = at.parentElement || (root && root !== at ? root.host : null)
    if (!at || at === document.body || at === document.documentElement) { break }
    if (/auto|scroll|hidden|clip/.test(getComputedStyle(at).overflow)) { found.push(at) }
  }
  return found
}

const outOf = (r, box) => r.bottom <= box.top || r.top >= box.bottom || r.right <= box.left || r.left >= box.right

// Fixed to the viewport, a popup follows its anchor as the page scrolls, resizes or reflows, in any scroller,
// and is lost once the anchor is removed, hidden or scrolled out of a scroller that clips it.
// Scroll events don't cross shadow roots, so each scroller gets its own listener.
const follow = (anchor, place, lost) => {
  let active = false
  let last = null
  let clips = []
  const check = () => {
    if (!active) { return }
    const r = anchor.getBoundingClientRect()
    if (!anchor.isConnected || (!r.width && !r.height) || clips.some(c => outOf(r, c.getBoundingClientRect()))) {
      stop()
      lost()
      return
    }
    const at = [r.left, r.top, r.width, r.height, window.innerWidth, window.innerHeight].join()
    if (at !== last) {
      if (last !== null) { place() }
      last = at
    }
  }
  const observer = typeof ResizeObserver === "function" ? new ResizeObserver(check) : null
  const targets = () => [window, ...clips]
  const start = () => {
    if (active) { return }
    active = true
    last = null
    clips = clippers(anchor)
    for (const t of targets()) { t.addEventListener("scroll", check, { capture: true, passive: true }) }
    window.addEventListener("resize", check)
    if (observer) {
      observer.observe(anchor)
      observer.observe(document.documentElement)
    }
    check()
  }
  const stop = () => {
    if (!active) { return }
    active = false
    for (const t of targets()) { t.removeEventListener("scroll", check, { capture: true }) }
    window.removeEventListener("resize", check)
    if (observer) { observer.disconnect() }
  }
  return { start, stop }
}

export function render({ model, el }) {
  const button = document.createElement("button")
  button.type = "button"
  button.className = "pa-model-button"
  button.setAttribute("aria-haspopup", "listbox")
  button.setAttribute("aria-expanded", "false")
  const current = document.createElement("span")
  current.className = "pa-model-current"
  const currentIcon = document.createElement("span")
  currentIcon.className = "pa-model-lead"
  button.append(currentIcon, current)
  button.insertAdjacentHTML("beforeend", CARET)
  const popup = document.createElement("div")
  popup.className = "pa-model-popup"
  popup.hidden = true
  raise(popup)
  const list = document.createElement("div")
  list.className = "pa-model-list"
  list.setAttribute("role", "listbox")
  const divider = document.createElement("div")
  divider.className = "pa-model-divider"
  divider.setAttribute("role", "separator")
  const actions = document.createElement("div")
  actions.className = "pa-model-actions"
  actions.setAttribute("role", "group")
  popup.append(list, divider, actions)
  // With a single model and no actions there is nothing to pick, so it is named in plain text where the button would be.
  // It takes the focus, so keyboard and screen reader users reach its id and why it is unavailable.
  const fixed = document.createElement("span")
  fixed.className = "pa-model-fixed"
  fixed.hidden = true
  fixed.tabIndex = 0
  fixed.setAttribute("role", "note")
  const tip = document.createElement("span")
  tip.className = "pa-model-tip"
  tip.id = `pa-model-tip-${Math.random().toString(36).slice(2)}`
  tip.setAttribute("role", "tooltip")
  tip.hidden = true
  raise(tip)
  fixed.setAttribute("aria-describedby", tip.id)
  el.append(button, fixed, tip, popup)

  const placeTip = () => {
    const rect = fixed.getBoundingClientRect()
    const { width, height } = tip.getBoundingClientRect()
    tip.style.left = `${Math.max(8, Math.min(rect.left, window.innerWidth - width - 8))}px`
    // Above the label, or under it at the top of the window, e.g. in a header.
    if (rect.top - 4 - height < 8) {
      tip.style.top = `${rect.bottom + 4}px`
      tip.style.bottom = ""
    } else {
      tip.style.top = ""
      tip.style.bottom = `${window.innerHeight - rect.top + 4}px`
    }
  }
  const hideTip = () => {
    tipTracker.stop()
    hide(tip)
  }
  const tipTracker = follow(fixed, placeTip, hideTip)
  const showTip = () => {
    if (fixed.hidden || !tip.textContent) { return }
    show(tip)
    placeTip()
    tipTracker.start()
  }
  fixed.addEventListener("mouseenter", showTip)
  fixed.addEventListener("mouseleave", () => { if (el.getRootNode().activeElement !== fixed) { hideTip() } })
  fixed.addEventListener("focus", showTip)
  fixed.addEventListener("blur", hideTip)
  fixed.addEventListener("keydown", (e) => {
    // A chat input would take Enter as sending the message.
    if (e.key === "Enter") {
      e.stopPropagation()
    } else if (e.key === "Escape" && !tip.hidden) {
      e.stopPropagation()
      hideTip()
    }
  })

  const usable = (i) => i.getAttribute("aria-disabled") !== "true"
  const items = () => [...list.querySelectorAll('[role="option"]'), ...actions.querySelectorAll(".pa-model-action")]

  const update = () => {
    // A host may not apply the component's visibility, e.g. in a chat input's footer, so it hides itself too.
    const count = model.options.length
    el.style.display = count ? "" : "none"
    const pill = model.variant === "pill"
    button.classList.toggle("pa-pill", pill)
    fixed.classList.toggle("pa-pill", pill)
    popup.classList.toggle("pa-pill", pill)
    const option = model.options.find(o => o.id === model.value)
    current.textContent = option ? option.label : ""
    currentIcon.replaceChildren(...(pill ? [icon(option && option.icon, MODEL)] : []))
    const only = count === 1 && !model.actions.length ? model.options[0] : null
    // Keep the focus where it was when the button turns into the label, or back.
    const active = el.getRootNode().activeElement
    const refocus = (only && active === button) || (!only && active === fixed)
    button.hidden = Boolean(only)
    fixed.hidden = !only
    if (only) {
      close(false)
      const name = document.createElement("span")
      name.className = "pa-model-sr"
      name.textContent = `${model.label}: `
      const parts = pill ? [icon(only.icon, MODEL), name, only.label] : [name, only.label]
      if (only.reason) {
        const state = document.createElement("span")
        state.className = "pa-model-state"
        state.insertAdjacentHTML("beforeend", WARNING)
        state.append("unavailable")
        parts.push(" ", state)
      }
      fixed.replaceChildren(...parts)
      fixed.classList.toggle("pa-model-unavailable", Boolean(only.reason))
      const details = [only.detail, only.tag, only.reason || only.description]
      tip.textContent = details.filter(Boolean).join(" · ")
      // Named in full, since a description alone is announced unreliably.
      const state = only.reason ? " unavailable" : ""
      const named = [`${model.label}: ${only.label}${state}`, tip.textContent].filter(Boolean)
      fixed.setAttribute("aria-label", named.join(", "))
      if (!tip.textContent) { hideTip() }
    } else {
      hideTip()
    }
    if (refocus) { (only ? fixed : button).focus() }
    button.setAttribute("aria-label", `${model.label}: ${option ? option.label : "none"}`)
    list.setAttribute("aria-label", model.label)
    actions.setAttribute("aria-label", `${model.label} actions`)
    list.replaceChildren(...model.options.map(o => {
      const item = document.createElement("div")
      item.className = "pa-model-option"
      item.setAttribute("role", "option")
      item.dataset.id = o.id
      item.tabIndex = -1
      const selected = o.id === model.value
      item.setAttribute("aria-selected", String(selected))
      const lead = document.createElement("span")
      lead.className = "pa-model-lead"
      lead.insertAdjacentHTML("beforeend", o.reason ? BLOCKED : selected ? CHECK : "")
      const text = document.createElement("span")
      text.className = "pa-model-text"
      const primary = document.createElement("span")
      primary.className = "pa-model-primary"
      primary.textContent = o.label
      text.append(primary)
      // In the pill's menu an unusable model shows only why, on one line, with the full text on hover.
      const terse = pill && o.reason
      const meta = [o.detail, o.tag].filter(Boolean).join(" · ")
      const lines = [
        ["pa-model-secondary", terse ? null : meta],
        ["pa-model-secondary", o.reason ? null : o.description],
        ["pa-model-reason", o.reason],
      ]
      for (const [cls, line] of lines) {
        if (!line) { continue }
        const span = document.createElement("span")
        span.className = cls
        span.textContent = line
        if (terse) { span.title = [meta, line].filter(Boolean).join(" · ") }
        text.append(span)
      }
      item.append(lead, text)
      if (o.reason) { item.setAttribute("aria-disabled", "true") }
      return item
    }))
    actions.replaceChildren(...model.actions.map((a, index) => {
      const link = a.href && SAFE_HREF.test(a.href.trim())
      const item = document.createElement(link ? "a" : "button")
      item.className = "pa-model-action"
      item.tabIndex = -1
      if (link) {
        item.href = a.href
        if (a.target) { item.target = a.target }
      } else {
        item.type = "button"
      }
      item.dataset.index = index
      const lead = document.createElement("span")
      lead.className = "pa-model-lead"
      if (a.icon) { lead.append(icon(a.icon, null, 18)) }
      const text = document.createElement("span")
      text.className = "pa-model-primary"
      text.textContent = a.label
      item.append(lead, text)
      return item
    }))
    divider.hidden = actions.hidden = !model.actions.length
  }

  const close = (refocus) => {
    if (popup.hidden) { return }
    tracker.stop()
    hide(popup)
    button.setAttribute("aria-expanded", "false")
    if (refocus) { button.focus() }
  }
  const place = () => {
    const rect = button.getBoundingClientRect()
    const anchor = composerBox(el)?.getBoundingClientRect()
    const { width, height } = popup.getBoundingClientRect()
    const pill = model.variant === "pill"
    let left = pill ? rect.right - width : (anchor ? anchor.left : rect.left)
    popup.style.left = `${Math.max(8, Math.min(left, window.innerWidth - width - 8))}px`
    // Below the button when it fits, as on a page; else above the composer, as in a chat docked at the bottom.
    if (pill && rect.bottom + 4 + height + 8 <= window.innerHeight) {
      popup.style.top = `${rect.bottom + 4}px`
      popup.style.bottom = ""
    } else {
      const top = anchor ? anchor.top - 6 : rect.top - 4
      popup.style.top = ""
      popup.style.bottom = `${window.innerHeight - top}px`
    }
  }
  const tracker = follow(button, place, () => close(false))
  const open = () => {
    show(popup)
    place()
    tracker.start()
    button.setAttribute("aria-expanded", "true")
    const all = items()
    const target = all.find(i => i.getAttribute("aria-selected") === "true") || all.find(usable)
    if (target) { target.focus() }
  }
  const pick = (item) => {
    if (!item || !usable(item)) { return }
    if (item.classList.contains("pa-model-action")) {
      model.send_msg({ action: Number(item.dataset.index) })
      close(true)
      return
    }
    model.value = item.dataset.id
    close(true)
  }

  button.addEventListener("click", () => popup.hidden ? open() : close(true))
  // Handled here, since a host such as a chat input may cancel Enter before it becomes a click.
  button.addEventListener("keydown", (e) => {
    if (["ArrowUp", "ArrowDown", "Enter", " "].includes(e.key)) {
      e.preventDefault()
      e.stopPropagation()
      if (popup.hidden) { open() } else if (e.key === "Enter" || e.key === " ") { close(true) }
    }
  })
  popup.addEventListener("click", (e) => {
    const item = e.target.closest('[role="option"], .pa-model-action')
    // A link navigates by itself.
    if (item && item.tagName === "A") { close(false); return }
    pick(item)
  })
  popup.addEventListener("keydown", (e) => {
    e.stopPropagation()
    const active = el.getRootNode().activeElement
    if (e.key === "Home" || e.key === "End") {
      e.preventDefault()
      const reachable = items().filter(usable)
      const target = e.key === "Home" ? reachable[0] : reachable[reachable.length - 1]
      if (target) { target.focus() }
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault()
      const all = items()
      const step = e.key === "ArrowDown" ? 1 : all.length - 1
      let at = all.indexOf(active)
      for (let n = 0; n < all.length; n++) {
        at = (at + step + all.length) % all.length
        if (usable(all[at])) { all[at].focus(); break }
      }
    } else if (e.key === "Enter" || e.key === " ") {
      if (active && active.tagName === "A" && e.key === "Enter") { close(false); return }
      e.preventDefault()
      if (active && active.tagName === "A") { active.click(); return }
      pick(active)
    } else if (e.key === "Escape" || e.key === "Tab") {
      close(e.key === "Escape")
    }
  })
  const outside = (e) => { if (!e.composedPath().includes(el)) { close(false) } }
  document.addEventListener("pointerdown", outside)
  model.on("remove", () => {
    document.removeEventListener("pointerdown", outside)
    tracker.stop()
    tipTracker.stop()
  })

  update()
  model.on(["options", "value", "label", "actions", "variant"], update)

  try {
    const stored = model.storage_key && window.localStorage.getItem(model.storage_key)
    if (stored) { model.stored = stored }
  } catch (e) {}
  model.on("value", () => {
    try {
      if (model.storage_key && model.value) { window.localStorage.setItem(model.storage_key, model.value) }
    } catch (e) {}
  })
}
"""

_MENU_CSS = """
:host { display: block; }
.pa-model-button {
  display: inline-flex; align-items: center; gap: 2px; height: 26px; box-sizing: border-box;
  max-width: 220px; padding: 2px 2px 2px 0;
  border: 0; border-radius: var(--mui-shape-borderRadius, 4px); background: transparent; cursor: pointer;
  color: var(--mui-palette-text-secondary, rgba(0, 0, 0, 0.6));
  font: 400 0.8125rem/1.5 var(--mui-font-family, Roboto, sans-serif);
}
.pa-model-current { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pa-model-caret { flex: none; }
.pa-model-fixed {
  display: inline-block; height: 26px; box-sizing: border-box; max-width: 220px; padding: 2px 2px 2px 0;
  cursor: default; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; vertical-align: top;
  color: var(--mui-palette-text-secondary, rgba(0, 0, 0, 0.6));
  font: 400 0.8125rem/22px var(--mui-font-family, Roboto, sans-serif);
}
.pa-model-fixed[hidden], .pa-model-button[hidden], .pa-model-tip[hidden], .pa-model-popup[hidden],
.pa-model-divider[hidden], .pa-model-actions[hidden] { display: none !important; }
/* Drawn inside the label, since the composer clips anything around it. */
.pa-model-fixed:focus-visible {
  outline: none; border-radius: 2px; box-shadow: inset 0 -2px 0 currentColor;
  background: var(--mui-palette-action-focus, rgba(0, 0, 0, 0.12));
}
.pa-model-unavailable { color: var(--mui-palette-text-disabled, rgba(0, 0, 0, 0.38)); }
.pa-model-state {
  display: inline-flex; align-items: center; gap: 2px; margin-left: 2px; vertical-align: top;
  color: var(--pa-model-warning);
}
.pa-model-state svg { align-self: center; }
/* Undoes the browser's centred, bordered box for a popover. */
.pa-model-tip, .pa-model-popup { inset: auto; margin: 0; }
.pa-model-tip {
  position: fixed; z-index: 1500; border: 0; overflow: visible; max-width: 320px; padding: 4px 8px; box-sizing: border-box;
  border-radius: var(--mui-shape-borderRadius, 4px); pointer-events: none; overflow-wrap: anywhere;
  background: var(--mui-palette-grey-700, rgba(97, 97, 97, 0.92)); color: var(--mui-palette-common-white, #fff);
  font: 500 0.6875rem/1.4 var(--mui-font-family, Roboto, sans-serif);
}
.pa-model-sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.pa-model-button:hover { color: var(--mui-palette-text-primary, rgba(0, 0, 0, 0.87)); }
.pa-model-button:focus-visible { outline: 2px solid currentColor; outline-offset: 1px; }

/* The pill: a tonal chip in the theme's primary colour, as tall as a small pmui Chip. Its text is
   the primary pulled towards the text colour, so a dark primary stays readable in dark mode. */
:host {
  --pa-model-primary: color-mix(in srgb, var(--mui-palette-primary-main, #0072b5) 65%, var(--mui-palette-text-primary, #000));
  --pa-model-primary-rgb: var(--mui-palette-primary-mainChannel, 0 114 181);
  --pa-model-tone: var(--mui-palette-action-selectedOpacity, 0.08);
}
.pa-model-button.pa-pill, .pa-model-fixed.pa-pill {
  display: inline-flex; align-items: center; gap: 6px; height: 28px; max-width: 240px;
  padding: 0 4px 0 10px; border: 0; border-radius: 14px;
  background: rgba(var(--pa-model-primary-rgb) / var(--pa-model-tone));
  color: var(--pa-model-primary); font: 400 0.8125rem/1 var(--mui-font-family, Roboto, sans-serif);
}
.pa-model-fixed.pa-pill { padding-right: 10px; }
.pa-model-button.pa-pill .pa-model-caret { margin-left: -2px; }
.pa-model-button.pa-pill .pa-model-lead { min-width: 0; color: inherit; }
.pa-model-button.pa-pill:hover, .pa-model-button.pa-pill[aria-expanded="true"] {
  background: rgba(var(--pa-model-primary-rgb) / calc(var(--pa-model-tone) + var(--mui-palette-action-hoverOpacity, 0.04)));
}
.pa-model-button.pa-pill:focus-visible { outline: 2px solid var(--pa-model-primary); outline-offset: 1px; }
.pa-model-fixed.pa-pill:focus-visible { box-shadow: none; outline: 2px solid var(--pa-model-primary); outline-offset: 1px; }
.pa-model-fixed.pa-pill.pa-model-unavailable {
  background: var(--mui-palette-action-hover, rgba(0, 0, 0, 0.04)); color: var(--mui-palette-text-secondary, rgba(0, 0, 0, 0.6));
}
.pa-model-icon { display: inline-flex; align-items: center; justify-content: center; flex: none; }
.pa-model-icon img { display: block; object-fit: contain; }
.pa-model-ligature {
  font-family: "Material Icons Outlined", "Material Icons"; font-weight: normal; font-style: normal; line-height: 1;
  letter-spacing: normal; text-transform: none; white-space: nowrap; direction: ltr; -webkit-font-smoothing: antialiased;
  font-feature-settings: "liga";
}

.pa-model-popup {
  position: fixed; z-index: 1500; min-width: 210px; max-width: 320px; max-height: 50vh; overflow-y: auto;
  padding: 4px 0; box-sizing: border-box; border-radius: var(--mui-shape-borderRadius, 6px);
  border: 1px solid var(--mui-palette-divider, rgba(0, 0, 0, 0.12));
  background: var(--mui-palette-background-paper, #fff); color: var(--mui-palette-text-primary, rgba(0, 0, 0, 0.87));
  box-shadow: var(--mui-shadows-8, 0 5px 5px -3px rgba(0,0,0,.2), 0 8px 10px 1px rgba(0,0,0,.14), 0 3px 14px 2px rgba(0,0,0,.12));
  background-image: var(--mui-overlays-8, none);
  font: 400 0.875rem/1.43 var(--mui-font-family, Roboto, sans-serif);
}
.pa-model-popup.pa-pill { width: max-content; min-width: 320px; max-width: min(360px, calc(100vw - 16px)); padding: 6px 0; }
.pa-model-option, .pa-model-action {
  display: flex; align-items: center; gap: 12px; min-height: 40px; padding: 6px 14px; box-sizing: border-box;
  cursor: pointer; outline: none;
}
.pa-model-action {
  width: 100%; border: 0; background: none; text-align: left; text-decoration: none; color: inherit; font: inherit;
}
.pa-model-text { display: flex; flex-direction: column; min-width: 0; line-height: 20px; }
.pa-model-text > span { overflow-wrap: anywhere; }
.pa-model-lead {
  display: inline-flex; align-items: center; justify-content: center; flex: none; min-width: 20px;
  color: var(--mui-palette-text-secondary, rgba(0, 0, 0, 0.6));
}
.pa-model-option[aria-selected="true"] .pa-model-lead { color: var(--pa-model-primary); }
.pa-model-option:hover, .pa-model-option:focus, .pa-model-action:hover, .pa-model-action:focus {
  background: var(--mui-palette-action-hover, rgba(0, 0, 0, 0.04));
}
.pa-model-option[aria-selected="true"] { background: rgba(var(--pa-model-primary-rgb) / var(--pa-model-tone)); }
.pa-model-option[aria-selected="true"]:hover, .pa-model-option[aria-selected="true"]:focus-visible {
  background: rgba(var(--pa-model-primary-rgb) / calc(var(--pa-model-tone) + var(--mui-palette-action-hoverOpacity, 0.04)));
}
.pa-model-option:focus-visible, .pa-model-action:focus-visible { box-shadow: inset 2px 0 0 var(--pa-model-primary); }
.pa-model-option[aria-disabled="true"] { cursor: default; }
.pa-model-option[aria-disabled="true"] .pa-model-primary { color: var(--mui-palette-text-secondary, rgba(0, 0, 0, 0.6)); }
.pa-model-secondary { font-size: 0.75rem; line-height: 16px; color: var(--mui-palette-text-secondary, rgba(0, 0, 0, 0.6)); }
/* The theme's warning colour, darkened in light mode and lightened in dark mode for contrast at this size. */
:host { --pa-model-warning: color-mix(in srgb, var(--mui-palette-warning-main, #ed6c02) 68%, var(--mui-palette-text-primary, #000)); }
.pa-model-reason { font-size: 0.75rem; line-height: 16px; color: var(--pa-model-warning); }
.pa-model-popup.pa-pill .pa-model-reason { overflow-wrap: normal; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pa-model-divider { margin: 6px 0; border-top: 1px solid var(--mui-palette-divider, rgba(0, 0, 0, 0.12)); }
"""


class ModelMenu(JSComponent):
    """
    The picker's button and list of models, or with a single model and no
    actions just its name. A native button and listbox, so it has an
    accessible name and lists each model's id, tag and description, or
    why it cannot be used, under its label, followed by the host's
    actions. It also keeps the pick in the browser's localStorage under
    ``storage_key``.
    """

    options = param.List(default=[], doc="""
        Dicts with an ``id``, a ``label`` and optionally a ``detail`` (the id
        shown under the label), ``tag``, ``icon``, ``description`` and ``reason``.""")

    actions = param.List(default=[], doc="Dicts with a ``label`` and optionally an ``icon``, ``href`` and ``target``.")

    variant = param.Selector(default="pill", objects=["pill", "compact"])

    value = param.String(default=None, allow_None=True)

    label = param.String(default="Model", doc="The accessible name of the button and the list.")

    storage_key = param.String(default="")

    stored = param.String(default=None, allow_None=True, doc="The id the browser had stored when it loaded.")

    _esm = _MENU_ESM

    _stylesheets = [_MENU_CSS]


class ModelPicker(Viewer):
    """
    A menu of the models the agent may run with, for a chat's composer.

    The picked model is set as the runner's ``model``, which an
    ``AgentRunner`` reads when a request starts, so a change applies from
    the next request and never to one that is running. Models the runner's
    ``unavailable_reason`` finds unusable, e.g. because the provider's API key is
    missing, are listed disabled with the reason under their label, and a
    model's id (when its label differs), ``tag`` and ``description`` are
    shown under its label too. ``actions`` follow the models below a
    divider, e.g. a link to where models are set up.
    With a single model and no actions there is nothing to pick, so the
    picker shows that model's name as plain text, marked when it cannot be
    used. The text takes the keyboard focus and shows the model's id and
    description, or why it is unavailable, as a tooltip that screen
    readers announce. With no models the picker is hidden.
    """

    models = param.List(default=[], doc="""
        The models to choose from: model ids, dicts of ``ModelChoice``
        fields or ``ModelChoice`` objects.""")

    value = param.String(default=None, allow_None=True, doc="""
        The id of the picked model. Defaults to the first usable model.""")

    runner = param.Parameter(default=None, doc="""
        The runner whose ``model`` follows the picked model, e.g. an
        ``AgentRunner``. Its ``unavailable_reason(model)``, if it has one, tells
        why a model cannot be used.""")

    remember = param.String(default=None, allow_None=True, doc="""
        A localStorage key under which the browser remembers the picked
        model, so the next session starts with it if it is still offered
        and usable. None remembers nothing.""")

    unavailable = param.Dict(default={}, constant=True, doc="Why each unusable model cannot be used, by id.")

    label = param.String(default="Model", doc="The accessible name of the picker.")

    actions = param.List(default=[], item_type=dict, doc="""
        Entries below the models, each a dict with a ``label`` and
        optionally an ``icon`` (as for ``ModelChoice.icon``), an ``href``
        (and its ``target``) to follow, or an ``on_click`` callable,
        called without arguments. An ``href`` is followed only when it is
        relative or an ``http(s):`` or ``mailto:`` URL.""")

    variant = param.Selector(default="pill", objects=["pill", "compact"], doc="""
        ``"pill"`` shows the picked model as a pill tinted with the theme's
        primary colour, with its icon (a globe by default), sized to sit
        beside Chips, and opens a menu under it; ``"compact"`` shows it as
        plain text.""")

    def __init__(self, **params):
        super().__init__(**params)
        self._menu = ModelMenu(
            label=self.label, storage_key=self.remember or "", variant=self.variant, margin=0,
        )
        self._menu.param.watch(self._on_select, "value")
        self._menu.param.watch(self._on_stored, "stored")
        self._menu.on_msg(self._on_msg)
        self._sync_models()
        self._sync_actions()

    def __panel__(self):
        return self._menu

    @property
    def choices(self) -> list[ModelChoice]:
        return self._choices

    def _check(self, choice: ModelChoice) -> str | None:
        check = getattr(self.runner, "unavailable_reason", None)
        if not callable(check):
            return None
        try:
            return check(choice.target)
        except Exception as e:
            return str(e) or type(e).__name__

    @param.depends("models", watch=True)
    def _sync_models(self):
        choices: dict[str, ModelChoice] = {}
        for spec in self.models:
            choice = ModelChoice.coerce(spec)
            choices.setdefault(choice.id, choice)
        self._choices = list(choices.values())
        reasons = {c.id: reason for c in self._choices if (reason := self._check(c))}
        with param.edit_constant(self):
            self.unavailable = reasons
        names = [c.name for c in self._choices]
        options = []
        for c in self._choices:
            # Models sharing a label are told apart by their ids.
            label = f"{c.name} ({c.id})" if names.count(c.name) > 1 and c.name != c.id else c.name
            option = {"id": c.id, "label": label}
            if label != c.id and not label.endswith(f"({c.id})"):
                option["detail"] = c.id
            for key in ("tag", "icon", "description"):
                if value := getattr(c, key):
                    option[key] = value
            if c.id in reasons:
                option["reason"] = f"Unavailable: {reasons[c.id]}"
            options.append(option)
        usable = self._usable
        value = self.value if self.value in usable else (usable[0] if usable else None)
        self._menu.param.update(options=options, value=value, visible=bool(self._choices))
        if value != self.value:
            self.value = value
        else:
            self._apply()

    @property
    def _usable(self) -> list[str]:
        return [c.id for c in self._choices if c.id not in self.unavailable]

    @param.depends("value", watch=True)
    def _apply(self):
        usable = self._usable
        if self.value not in usable and (self.value is not None or usable):
            # An id that is not offered or not usable falls back to the default.
            self.value = usable[0] if usable else None
            return
        self._menu.value = self.value
        choice = next((c for c in self._choices if c.id == self.value), None)
        if self.runner is not None and choice is not None:
            self.runner.model = choice.target

    def _on_select(self, event):
        if event.new in self._usable:
            self.value = event.new

    def _on_stored(self, event):
        if event.new in self._usable:
            self.value = event.new

    @param.depends("remember", "label", "variant", watch=True)
    def _sync_menu(self):
        self._menu.param.update(storage_key=self.remember or "", label=self.label, variant=self.variant)

    @param.depends("actions", watch=True)
    def _sync_actions(self):
        if any(not action.get("label") for action in self.actions):
            raise ValueError("A model picker action needs a label.")
        actions = []
        for action in self.actions:
            entry = {k: action[k] for k in ("label", "icon", "target") if action.get(k)}
            if (href := action.get("href")) and _safe_href(href):
                entry["href"] = href
            actions.append(entry)
        # Set together, so a click always finds the callback of the entry the menu showed.
        self._callbacks = [action.get("on_click") for action in self.actions]
        self._menu.actions = actions

    def _on_msg(self, event: Any):
        msg = event.data
        index = msg.get("action") if isinstance(msg, dict) else None
        if not isinstance(index, int) or not 0 <= index < len(self._callbacks):
            return
        on_click: Callable[[], Any] | None = self._callbacks[index]
        if callable(on_click):
            on_click()


__all__ = ["ModelChoice", "ModelPicker"]
