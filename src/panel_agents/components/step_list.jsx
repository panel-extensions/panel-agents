import {useEffect, useMemo, useState} from "react"
import {Box, Button, ButtonBase, CircularProgress as Spinner, IconButton, Menu, MenuItem, Tooltip} from "@mui/material"

const ICONS = {
  success: "check_circle",
  failed: "error",
  denied: "block",
  running: "progress_activity",
  pending: "progress_activity",
  stopped: "error",
}

const NOTICE_ICONS = {info: "info", warning: "warning_amber", error: "error_outline"}

const CSS = `
:host { width: 100%; }
.pa-icon { font-family: 'Material Icons', 'Material Symbols Outlined'; font-weight: normal; font-style: normal;
  line-height: 1; letter-spacing: normal; text-transform: none; white-space: nowrap; direction: ltr;
  font-feature-settings: 'liga'; -webkit-font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased; }
.pa-step-list { width: 100%; box-sizing: border-box; }
.pa-step-list.open { border: 1px solid var(--mui-palette-divider); border-radius: var(--mui-shape-borderRadius, 8px);
  padding: 4px 12px 8px 8px; }
.pa-step-list-head { display: flex; align-items: center; min-width: 0; }
.pa-step-list-summary .MuiButton-root { text-transform: none; font-weight: 400; justify-content: flex-start;
  color: var(--mui-palette-text-secondary); padding-left: 4px; padding-right: 4px; min-width: 0; text-align: left; }
.pa-step-list-summary .MuiButton-startIcon .pa-icon { font-size: 1.25rem; }
.pa-step-list-summary.success .MuiButton-startIcon { color: var(--mui-palette-success-main); }
.pa-step-list-summary.failed .MuiButton-startIcon { color: var(--mui-palette-error-main); }
.pa-step-list-summary.stopped .MuiButton-startIcon { color: var(--mui-palette-text-secondary); }
.pa-step-list-summary.running .MuiButton-startIcon { color: var(--mui-palette-primary-main); }
.pa-step-list-note { color: var(--mui-palette-error-main); white-space: nowrap; font-size: 0.875rem; margin-left: 4px; }
.pa-time { font-variant-numeric: tabular-nums; }
.pa-step { display: grid; grid-template-columns: 24px 1fr auto; column-gap: 8px; align-items: start;
  padding: 4px 0; font-size: 0.875rem; color: var(--mui-palette-text-primary); }
.pa-step-icon { font-size: 1.25rem; line-height: 20px; display: inline-block; }
.pa-step-icon.success { color: var(--mui-palette-success-main); }
.pa-step-icon.failed, .pa-step-icon.denied { color: var(--mui-palette-error-main); }
.pa-step-icon.stopped { color: var(--mui-palette-text-secondary); }
.pa-step-icon.running, .pa-step-icon.pending { color: var(--mui-palette-primary-main); }
.pa-step-label { font-weight: 500; }
.pa-step.running .pa-step-label { color: var(--mui-palette-primary-main); }
.pa-step.failed .pa-step-label { color: var(--mui-palette-error-main); }
.pa-step-detail { color: var(--mui-palette-text-secondary); font-size: 0.8125rem; margin-top: 2px; overflow-wrap: anywhere; }
.pa-step-error { color: var(--mui-palette-error-main); font-size: 0.8125rem; margin-top: 2px; white-space: pre-line; }
.pa-step-approval { font-size: 0.8125rem; color: var(--mui-palette-success-main); }
.pa-step-approval.denied { color: var(--mui-palette-error-main); }
.pa-step-time { color: var(--mui-palette-text-secondary); font-size: 0.8125rem; white-space: nowrap; }
.pa-step-code { grid-column: 2 / 4; position: relative; margin: 8px 0 0; }
.pa-step-code pre { margin: 0; padding: 8px 36px 8px 12px; border-radius: 4px;
  background: var(--mui-palette-action-hover); font-size: 0.8125rem; white-space: pre-wrap; overflow-x: auto; }
.pa-copy { position: absolute; top: 2px; right: 2px; }
.pa-step-links { display: flex; flex-wrap: wrap; margin-left: 32px; }
.pa-step-list-foot { display: flex; align-items: center; gap: 4px; margin: 4px 0 0 32px; flex-wrap: wrap; }
.pa-model-label { color: var(--mui-palette-text-secondary); font-size: 0.75rem; margin-right: auto; }
.pa-text-button.MuiButton-root { text-transform: none; }
.pa-model-call-list { font-size: 0.8125rem; color: var(--mui-palette-text-secondary); padding: 4px 0 4px 32px; }
.pa-model-call-list div { padding: 2px 0; font-variant-numeric: tabular-nums; }
.pa-notice { display: flex; gap: 12px; border-radius: var(--mui-shape-borderRadius, 8px); padding: 12px 16px;
  box-sizing: border-box; width: 100%; margin: 8px 0; }
.pa-notice.info { background: color-mix(in srgb, var(--mui-palette-primary-main) 9%, transparent); }
.pa-notice.warning { background: color-mix(in srgb, var(--mui-palette-warning-main) 14%, transparent); }
.pa-notice.error { background: color-mix(in srgb, var(--mui-palette-error-main) 10%, transparent); }
.pa-notice-icon { font-size: 1.5rem; }
.pa-notice.info .pa-notice-icon { color: var(--mui-palette-primary-main); }
.pa-notice.warning .pa-notice-icon { color: var(--mui-palette-warning-dark); }
.pa-notice.error .pa-notice-icon { color: var(--mui-palette-error-main); }
.pa-notice-body { flex: 1 1 auto; min-width: 0; }
.pa-notice-title { font-weight: 500; font-size: 0.875rem; line-height: 1.57; color: var(--mui-palette-text-primary); }
.pa-notice-text { font-size: 0.875rem; line-height: 1.43; color: var(--mui-palette-text-primary); }
.pa-notice-actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
.pa-notice-details { position: relative; margin-top: 8px; }
.pa-notice-details pre { margin: 0; padding-right: 36px; white-space: pre-wrap; overflow-wrap: anywhere;
  font-family: monospace; font-size: 0.8125rem; color: var(--mui-palette-text-secondary); }
.pa-answer-placeholder { margin-top: 12px; border: 1.5px dashed var(--mui-palette-divider);
  border-radius: var(--mui-shape-borderRadius, 8px); padding: 12px 16px 16px; }
.pa-placeholder-note { display: flex; align-items: center; gap: 8px; color: var(--mui-palette-text-secondary); font-size: 0.875rem; }
.pa-placeholder-note .pa-icon { font-size: 1.25rem; padding: 4px; border-radius: 4px; background: var(--mui-palette-action-hover); }
.pa-dots i { display: inline-block; width: 5px; height: 5px; margin-left: 4px; border-radius: 50%;
  background: var(--mui-palette-text-secondary); animation: pa-dot 1.2s infinite ease-in-out; }
.pa-dots i:nth-child(2) { animation-delay: 0.2s; } .pa-dots i:nth-child(3) { animation-delay: 0.4s; }
@keyframes pa-dot { 0%, 80%, 100% { opacity: 0.3; } 40% { opacity: 1; } }
.pa-placeholder-bars { display: flex; align-items: flex-end; gap: 12px; height: 130px; margin-top: 12px;
  border-bottom: 1px solid var(--mui-palette-divider); }
.pa-placeholder-bars i { flex: 1; border-radius: 4px 4px 0 0; background: var(--mui-palette-action-hover); }
.pa-log { width: 100%; box-sizing: border-box; font-size: 0.8125rem; color: var(--mui-palette-text-primary); }
.pa-log-head.MuiButtonBase-root, .pa-row-head.MuiButtonBase-root, .pa-log-fold.MuiButtonBase-root {
  display: flex; align-items: center; justify-content: flex-start; gap: 6px; width: 100%; box-sizing: border-box;
  padding: 0 4px; border-radius: 4px; text-align: left; font: inherit; color: inherit; }
.pa-log-head.MuiButtonBase-root { min-height: 28px; }
.pa-row-head.MuiButtonBase-root, .pa-log-fold.MuiButtonBase-root { min-height: 24px; }
.pa-log-fold.MuiButtonBase-root { color: var(--mui-palette-text-secondary); }
.pa-row-head.static { cursor: default; }
.pa-log-head:hover, .pa-row-head:not(.static):hover, .pa-log-fold:hover { background: var(--mui-palette-action-hover); }
.pa-log-head.Mui-focusVisible, .pa-row-head.Mui-focusVisible, .pa-log-fold.Mui-focusVisible {
  outline: 2px solid var(--mui-palette-primary-main); outline-offset: -2px; }
.pa-log-status { font-size: 1.125rem; flex: 0 0 auto; }
.pa-log.success .pa-log-status { color: var(--mui-palette-success-main); }
.pa-log.failed .pa-log-status { color: var(--mui-palette-error-main); }
.pa-log.stopped .pa-log-status { color: var(--mui-palette-text-secondary); }
.pa-log.running .pa-log-status { color: var(--mui-palette-primary-main); }
.pa-log-status, .pa-row-icon, .pa-log-chevron, .pa-row-chevron { width: 1em; overflow: hidden; }
.pa-spinner { display: inline-flex; align-items: center; justify-content: center; height: 1em; }
.pa-log-title { flex: 0 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  color: var(--mui-palette-text-secondary); }
.pa-log-lead { font-weight: 500; color: var(--mui-palette-text-primary); }
.pa-log.running .pa-log-lead { color: var(--mui-palette-primary-main); }
.pa-log-note { flex: 0 0 auto; color: var(--mui-palette-error-main); white-space: nowrap; }
.pa-log-chevron, .pa-row-chevron { flex: 0 0 auto; font-size: 1.125rem; color: var(--mui-palette-text-secondary); }
.pa-log-chevron { margin-left: auto; }
.pa-log-rows, .pa-log-pinned { margin-left: 12px; padding-left: 8px; border-left: 1px solid var(--mui-palette-divider); }
.pa-row-icon { font-size: 1rem; flex: 0 0 auto; }
.pa-row.success .pa-row-icon { color: var(--mui-palette-success-main); }
.pa-row.failed .pa-row-icon, .pa-row.denied .pa-row-icon { color: var(--mui-palette-error-main); }
.pa-row.stopped .pa-row-icon { color: var(--mui-palette-text-secondary); }
.pa-row.running .pa-row-icon, .pa-row.pending .pa-row-icon { color: var(--mui-palette-primary-main); }
.pa-row-label { flex: 0 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pa-row.running .pa-row-label, .pa-row.pending .pa-row-label { color: var(--mui-palette-primary-main); }
.pa-row.failed .pa-row-label, .pa-row.denied .pa-row-label { color: var(--mui-palette-error-main); }
.pa-row-detail { flex: 0 1000 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  color: var(--mui-palette-text-secondary); font-size: 0.75rem; }
.pa-row-time { margin-left: auto; padding-left: 8px; flex: 0 0 auto; color: var(--mui-palette-text-secondary);
  font-size: 0.75rem; white-space: nowrap; }
.pa-row-chevron { width: 18px; }
.pa-row-error, .pa-row-note { margin: 0 0 2px 26px; font-size: 0.75rem; line-height: 1.35; overflow-wrap: anywhere; }
.pa-row-error { color: var(--mui-palette-error-main); display: -webkit-box; -webkit-line-clamp: 2;
  -webkit-box-orient: vertical; overflow: hidden; white-space: pre-line; }
.pa-log-pinned .pa-row-error { -webkit-line-clamp: 1; }
.pa-row-note { color: var(--mui-palette-text-secondary); }
.pa-row-body { margin: 2px 0 6px 26px; }
.pa-row-box { position: relative; border-radius: 4px; background: var(--mui-palette-action-hover); padding: 8px 36px 8px 10px; }
.pa-row-box pre { margin: 0; font-size: 0.75rem; line-height: 1.45; white-space: pre-wrap; overflow-wrap: anywhere; }
.pa-row-box pre + pre { margin-top: 8px; }
.pa-diff-del, .pa-row-box-error { color: var(--mui-palette-error-main); }
.pa-diff-add { color: var(--mui-palette-success-main); }
.pa-row-box-note { color: var(--mui-palette-text-secondary); }
.pa-row-approval { font-size: 0.75rem; margin-top: 4px; color: var(--mui-palette-success-main); }
.pa-row-approval.denied { color: var(--mui-palette-error-main); }
.pa-log-foot { display: flex; align-items: center; gap: 4px; min-height: 24px; padding-left: 4px; flex-wrap: wrap; }
.pa-log-foot .pa-model-label { margin-right: auto; }
.pa-log-foot .MuiButton-root { padding-top: 0; padding-bottom: 0; font-size: 0.75rem; }
.pa-log .pa-model-call-list { padding: 2px 0 2px 4px; font-size: 0.75rem; }
.pa-compact .pa-answer-placeholder { margin-top: 8px; padding: 10px 12px 12px; }
.pa-compact .pa-placeholder-bars { height: 72px; margin-top: 8px; }
`

const BARS = [90, 38, 34, 28, 24, 20, 16, 12]

function Icon({name, className = ""}) {
  return <span className={`pa-icon ${className}`} aria-hidden="true">{name}</span>
}

function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || seconds < 0) {
    return ""
  }
  if (seconds < 1) {
    return `${Math.round(seconds * 1000)} ms`
  }
  if (seconds < 60) {
    return `${seconds.toFixed(1)} s`
  }
  const total = Math.round(seconds)
  const minutes = Math.floor(total / 60)
  const rest = total % 60
  return rest ? `${minutes} min ${rest} s` : `${minutes} min`
}

// How far the server's clock is ahead of the browser's, in seconds.
function useOffset(clock) {
  return useMemo(() => (clock ? clock - Date.now() / 1000 : 0), [clock])
}

// Isolated to the timer span so each tick re-renders only that element.
function useServerNow(offset, active) {
  const [now, setNow] = useState(() => Date.now() / 1000)
  useEffect(() => {
    if (!active) {
      return undefined
    }
    setNow(Date.now() / 1000)
    const timer = setInterval(() => setNow(Date.now() / 1000), 100)
    return () => clearInterval(timer)
  }, [active])
  return now + offset
}

function elapsed(item, now) {
  if (item.duration !== null && item.duration !== undefined) {
    return item.duration
  }
  if (item.started !== null && item.started !== undefined) {
    return Math.max(0, now - item.started)
  }
  return null
}

function Elapsed({item, offset, active, className, prefix = "", always = false}) {
  const now = useServerNow(offset, active && (item.duration === null || item.duration === undefined))
  const text = formatDuration(elapsed(item, now))
  if (!text && !always) {
    return null
  }
  return <span className={className}>{text ? `${prefix}${text}` : ""}</span>
}

function CopyButton({text, label}) {
  const [copied, setCopied] = useState(false)
  const copy = () => {
    navigator.clipboard?.writeText(text).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    }, () => {})
  }
  return (
    <Tooltip title={copied ? "Copied" : label}>
      <IconButton className="pa-copy" size="small" aria-label={label} onClick={copy}>
        <Icon name={copied ? "check" : "content_copy"}/>
      </IconButton>
    </Tooltip>
  )
}

function Step({step, offset, active}) {
  const title = step.label || ""
  const aria = step.detail ? `${title}. ${step.detail}` : title
  return (
    <div className={`pa-step ${step.status}`} role="listitem" aria-label={aria}>
      <StatusIcon status={step.status} className={`pa-step-icon ${step.status}`}/>
      <div>
        <div className="pa-step-label">{title}</div>
        {step.detail ? <div className="pa-step-detail">{step.detail}</div> : null}
        {step.error ? <div className="pa-step-error">{step.error}</div> : null}
        {step.approval ? <div className={`pa-step-approval ${step.status}`}>{step.approval}</div> : null}
      </div>
      <Elapsed item={step} offset={offset} active={active} className="pa-step-time pa-time" always/>
      {step.code ? (
        <div className="pa-step-code">
          <pre>{step.code}</pre>
          <CopyButton text={step.code} label={step.code_label || "Copy"}/>
        </div>
      ) : null}
    </div>
  )
}

function NoticeAction({action, onClick}) {
  const [anchor, setAnchor] = useState(null)
  const button = (
    <Button
      className="pa-notice-action pa-text-button"
      size="small"
      variant={action.variant || "outlined"}
      startIcon={action.icon ? <Icon name={action.icon}/> : undefined}
      endIcon={action.menu?.length ? <Icon name="arrow_drop_down"/> : undefined}
      onClick={(event) => (action.menu?.length ? setAnchor(event.currentTarget) : onClick(null))}
    >
      {action.label}
    </Button>
  )
  if (!action.menu?.length) {
    return button
  }
  return (
    <>
      {button}
      <Menu anchorEl={anchor} open={Boolean(anchor)} onClose={() => setAnchor(null)}>
        {action.menu.map((item, index) => (
          <MenuItem key={index} onClick={() => { setAnchor(null); onClick(index) }}>{item}</MenuItem>
        ))}
      </Menu>
    </>
  )
}

function NoticeBanner({notice, onAction}) {
  const [details, setDetails] = useState(false)
  const iconName = notice.icon || NOTICE_ICONS[notice.severity] || "info"
  return (
    <div className={`pa-notice ${notice.severity}`} role="status">
      <Icon name={iconName} className="pa-notice-icon"/>
      <div className="pa-notice-body">
        <div className="pa-notice-title">{notice.title}</div>
        {notice.text ? <div className="pa-notice-text">{notice.text}</div> : null}
        {notice.actions?.length ? (
          <div className="pa-notice-actions">
            {notice.actions.map((action, index) => (
              <NoticeAction
                key={index}
                action={action}
                onClick={(item) => (action.details ? setDetails(!details) : onAction(index, item))}
              />
            ))}
          </div>
        ) : null}
        {details ? (
          <div className="pa-notice-details">
            <pre className="pa-notice-details-text">{notice.details}</pre>
            <CopyButton text={notice.details || ""} label="Copy details"/>
          </div>
        ) : null}
      </div>
    </div>
  )
}

function Placeholder({text, icon}) {
  return (
    <div className="pa-answer-placeholder" role="status">
      <div className="pa-placeholder-note">
        <Icon name={icon || "bar_chart"}/>
        {text}
        <span className="pa-dots" aria-hidden="true"><i/><i/><i/></span>
      </div>
      <div className="pa-placeholder-bars" aria-hidden="true">
        {BARS.map((height, index) => <i key={index} style={{height: `${height}%`}}/>)}
      </div>
    </div>
  )
}

const FAILED = new Set(["failed", "denied"])

function StatusIcon({status, className, done = ICONS.success}) {
  if (status === "running" || status === "pending") {
    return (
      <span className={`${className} pa-spinner`} aria-hidden="true">
        <Spinner size="0.75em" thickness={5} color="inherit"/>
      </span>
    )
  }
  return <Icon name={status === "success" ? done : (ICONS[status] || ICONS.success)} className={className}/>
}

function formatClock(seconds) {
  const total = Math.max(0, Math.floor(seconds))
  const minutes = Math.floor(total / 60)
  const rest = String(total % 60).padStart(2, "0")
  return `${minutes}:${rest}`
}

function Clock({started, offset}) {
  const now = useServerNow(offset, true)
  return <span className="pa-time pa-log-clock">{formatClock(now - started)}</span>
}

function plural(count, word) {
  return `${count} ${word}${count === 1 ? "" : "s"}`
}

// The summary reads as a clause after the step count, so a leading capital is
// lowered unless it starts an acronym or a name such as "SQL".
function asClause(text) {
  return /^[A-Z][a-z]/.test(text) ? text[0].toLowerCase() + text.slice(1) : text
}

function headerParts({status, summary, duration, count}) {
  const running = status === "running"
  let lead = ""
  if (running) {
    lead = "Working"
  } else if (duration !== null && duration !== undefined) {
    lead = `${status === "stopped" ? "Stopped after" : "Worked for"} ${formatDuration(duration)}`
  }
  const rest = []
  if (!running && count) {
    rest.push(plural(count, "step"))
  }
  if (summary) {
    rest.push(lead || rest.length ? asClause(summary) : summary)
  }
  return {lead, rest}
}

function hasBody(step) {
  return Boolean(step.details || step.diff || step.code || step.error || step.approval || step.action_label)
}

function DiffLines({text}) {
  return (
    <pre className="pa-row-diff">
      {text.split("\n").map((line, index) => {
        const kind = line.startsWith("+") ? "pa-diff-add" : line.startsWith("-") ? "pa-diff-del" : ""
        return <div key={index} className={kind}>{line || "\u00a0"}</div>
      })}
    </pre>
  )
}

function RowBody({step, onAction}) {
  const parts = [step.details, step.diff, step.code, step.error, step.note].filter(Boolean)
  return (
    <div className="pa-row-body">
      {parts.length ? (
        <div className="pa-row-box">
          {step.details ? <pre className="pa-row-details">{step.details}</pre> : null}
          {step.diff ? <DiffLines text={step.diff}/> : null}
          {step.code ? <pre className="pa-row-code">{step.code}</pre> : null}
          {step.error || step.note ? (
            <pre>
              {step.error ? <div className="pa-row-box-error">{step.error}</div> : null}
              {step.note ? <div className="pa-row-box-note">{step.note}</div> : null}
            </pre>
          ) : null}
          <CopyButton text={parts.join("\n\n")} label={step.code ? (step.code_label || "Copy") : "Copy details"}/>
        </div>
      ) : null}
      {step.approval ? <div className={`pa-row-approval ${step.status}`}>{step.approval}</div> : null}
      {step.action_label ? (
        <Button
          className="pa-step-link pa-text-button"
          size="small"
          variant="text"
          startIcon={<Icon name={step.action_icon || "code"}/>}
          onClick={() => onAction(step.id)}
        >
          {step.action_label}
        </Button>
      ) : null}
    </div>
  )
}

function Row({step, offset, active, onAction}) {
  const [expanded, setExpanded] = useState(false)
  const expandable = hasBody(step)
  const title = step.label || ""
  const aria = [title, step.detail, FAILED.has(step.status) || step.status === "stopped" ? step.status : ""]
    .filter(Boolean).join(". ")
  const content = (
    <>
      <StatusIcon status={step.status} className="pa-row-icon"/>
      <span className="pa-row-label">{title}</span>
      {step.detail ? <span className="pa-row-detail">{step.detail}</span> : null}
      <Elapsed item={step} offset={offset} active={active} className="pa-row-time pa-time" always/>
      <Icon name={expandable ? (expanded ? "expand_less" : "chevron_right") : ""} className="pa-row-chevron"/>
    </>
  )
  return (
    <div className={`pa-row ${step.status}`} role="listitem">
      {expandable ? (
        <ButtonBase
          className="pa-row-head"
          aria-expanded={expanded}
          aria-label={aria}
          onClick={() => setExpanded(!expanded)}
        >
          {content}
        </ButtonBase>
      ) : (
        <div className="pa-row-head MuiButtonBase-root static" aria-label={aria}>{content}</div>
      )}
      {expanded ? <RowBody step={step} onAction={onAction}/> : (
        <>
          {step.error ? <div className="pa-row-error">{step.error}</div> : null}
          {step.error && step.note ? <div className="pa-row-note">{step.note}</div> : null}
        </>
      )}
    </div>
  )
}

function foldSteps(steps, maxRows, showAll) {
  const indexed = steps.map((step, index) => ({step, index}))
  if (showAll || !maxRows || steps.length <= maxRows) {
    return {rows: indexed, hidden: 0}
  }
  const cut = steps.length - maxRows
  const rows = indexed.filter(({step, index}) => index >= cut || FAILED.has(step.status))
  return {rows, hidden: steps.length - rows.length}
}

function WorkLog({
  model, summary, note, status, open, toggle, started, duration, offset, steps, maxRows,
  modelLabel, modelCalls, showTrace, traceLabel,
}) {
  const [showModels, setShowModels] = useState(false)
  const [showAll, setShowAll] = useState(false)
  const running = status === "running"
  const {lead, rest} = headerParts({status, summary, duration, count: steps.length})
  const showClock = running && started !== null && started !== undefined
  const runningText = running && steps.length ? [`step ${steps.length}`] : []
  const now = Date.now() / 1000 + offset
  const ariaText = running
    ? [`${lead}${showClock ? ` ${formatClock(now - started)}` : ""}`, ...runningText].join(" · ")
    : [lead, ...rest].filter(Boolean).join(" · ")
  const onAction = (id) => model.send_msg({type: "step_action", step: id})
  const {rows, hidden} = foldSteps(steps, maxRows, showAll)
  const pinned = steps.map((step, index) => ({step, index})).filter(({step}) => FAILED.has(step.status))
  const hasFooter = Boolean(modelLabel || modelCalls.length || showTrace)
  const tail = running ? runningText : rest

  return (
    <div className={`pa-log ${status}${open ? " open" : ""}`}>
      <ButtonBase
        className="pa-log-head"
        aria-expanded={open}
        aria-label={`${ariaText}${note ? `, ${note}` : ""}, ${open ? "collapse" : "expand"}`}
        onClick={toggle}
      >
        <StatusIcon status={status} done="check" className="pa-log-status"/>
        <span className="pa-log-title">
          {lead ? <span className="pa-log-lead">{lead}</span> : null}
          {showClock ? <>{" "}<Clock started={started} offset={offset}/></> : null}
          {tail.length ? `${lead ? " · " : ""}${tail.join(" · ")}` : null}
        </span>
        {note ? <span className="pa-log-note">{note}</span> : null}
        <Icon name={open ? "expand_less" : "expand_more"} className="pa-log-chevron"/>
      </ButtonBase>
      {open ? (
        <div className="pa-log-rows">
          {hidden || showAll ? (
            <ButtonBase className="pa-log-fold" aria-expanded={showAll} onClick={() => setShowAll(!showAll)}>
              <Icon name={showAll ? "unfold_less" : "unfold_more"} className="pa-row-icon"/>
              <span>{showAll ? "Hide earlier steps" : plural(hidden, "earlier step")}</span>
            </ButtonBase>
          ) : null}
          <div role="list" aria-label={summary || "Steps"}>
            {rows.map(({step, index}) => (
              <Row key={`${index}-${step.id}`} step={step} offset={offset} active={running} onAction={onAction}/>
            ))}
          </div>
          {hasFooter ? (
            <div className="pa-log-foot pa-step-list-foot">
              <span className="pa-model-label">{modelLabel}</span>
              {modelCalls.length ? (
                <Button className="pa-show-model-calls pa-text-button" size="small" variant="text" onClick={() => setShowModels(!showModels)}>
                  {showModels ? "Hide model calls" : "Show model calls"}
                </Button>
              ) : null}
              {showTrace ? (
                <Button className="pa-open-trace pa-text-button" size="small" variant="text" onClick={() => model.send_msg({type: "trace"})}>
                  {traceLabel || "Open trace"}
                </Button>
              ) : null}
            </div>
          ) : null}
          {showModels && modelCalls.length ? (
            <div className="pa-model-call-list">
              {modelCalls.map((line, index) => <div key={index}>{line}</div>)}
            </div>
          ) : null}
        </div>
      ) : pinned.length ? (
        <div className="pa-log-pinned" role="list" aria-label="Failed steps">
          {pinned.map(({step, index}) => (
            <Row key={`${index}-${step.id}`} step={step} offset={offset} active={running} onAction={onAction}/>
          ))}
        </div>
      ) : null}
    </div>
  )
}

export function render({model}) {
  const [summary] = model.useState("summary")
  const [note] = model.useState("note")
  const [status] = model.useState("status")
  const [open, setOpen] = model.useState("open")
  const [started] = model.useState("started")
  const [duration] = model.useState("duration")
  const [clock] = model.useState("clock")
  const [steps] = model.useState("steps")
  const [modelLabel] = model.useState("model_label")
  const [modelCalls] = model.useState("model_calls")
  const [showTrace] = model.useState("show_trace")
  const [traceLabel] = model.useState("trace_label")
  const [notices] = model.useState("notices")
  const [placeholder] = model.useState("placeholder")
  const [placeholderText] = model.useState("placeholder_text")
  const [placeholderIcon] = model.useState("placeholder_icon")
  const [showSteps] = model.useState("show_steps")
  const [variant] = model.useState("variant")
  const [maxRows] = model.useState("max_rows")

  const [showModels, setShowModels] = useState(false)

  const running = status === "running"
  const offset = useOffset(clock)
  const elapsedText = formatDuration(elapsed({duration, started}, Date.now() / 1000 + offset))
  const label = elapsedText ? `${summary} · ${elapsedText}` : summary
  const toggle = () => {
    const next = !open
    setOpen(next)
    model.send_msg({type: "toggle", open: next})
  }
  const linkedSteps = steps.filter((step) => step.action_label)
  const hasFooter = Boolean(modelLabel || modelCalls.length || showTrace)

  const compact = variant !== "summary"

  return (
    <>
      <style>{CSS}</style>
      {showSteps && compact ? (
        <WorkLog
          model={model}
          summary={summary}
          note={note}
          status={status}
          open={open}
          toggle={toggle}
          started={started}
          duration={duration}
          offset={offset}
          steps={steps}
          maxRows={maxRows}
          modelLabel={modelLabel}
          modelCalls={modelCalls}
          showTrace={showTrace}
          traceLabel={traceLabel}
        />
      ) : null}
      {showSteps && !compact ? (
        <div className={`pa-step-list${open ? " open" : ""}`}>
          <div className="pa-step-list-head">
            <Box component="span" className={`pa-step-list-summary ${status}`} sx={{minWidth: 0}}>
              <Button
                variant="text"
                size="small"
                aria-expanded={open}
                aria-label={`${label}${note ? `, ${note}` : ""}, ${open ? "collapse" : "expand"}`}
                startIcon={<StatusIcon status={status} className="pa-icon"/>}
                endIcon={<Icon name={open ? "expand_less" : "expand_more"}/>}
                onClick={toggle}
              >
                <span>{summary}<Elapsed item={{duration, started}} offset={offset} active={running} className="pa-time" prefix=" · "/></span>
              </Button>
            </Box>
            {note ? <span className="pa-step-list-note">· {note}</span> : null}
          </div>
          {open ? (
            <div className="pa-step-list-body">
              <div role="list" aria-label={summary || "Steps"}>
                {steps.map((step, index) => <Step key={`${index}-${step.id}`} step={step} offset={offset} active={running}/>)}
              </div>
              {linkedSteps.length ? (
                <div className="pa-step-links">
                  {linkedSteps.map((step, index) => (
                    <span key={`${index}-${step.id}`} className="pa-step-link">
                      <Button
                        className="pa-text-button"
                        size="small"
                        variant="text"
                        startIcon={<Icon name={step.action_icon || "code"}/>}
                        onClick={() => model.send_msg({type: "step_action", step: step.id})}
                      >
                        {step.action_label}
                      </Button>
                    </span>
                  ))}
                </div>
              ) : null}
              {hasFooter ? (
                <div className="pa-step-list-foot">
                  <span className="pa-model-label">{modelLabel}</span>
                  {modelCalls.length ? (
                    <Button className="pa-show-model-calls pa-text-button" size="small" variant="text" onClick={() => setShowModels(!showModels)}>
                      {showModels ? "Hide model calls" : "Show model calls"}
                    </Button>
                  ) : null}
                  {showTrace ? (
                    <Button className="pa-open-trace pa-text-button" size="small" variant="text" onClick={() => model.send_msg({type: "trace"})}>
                      {traceLabel || "Open trace"}
                    </Button>
                  ) : null}
                </div>
              ) : null}
              {showModels && modelCalls.length ? (
                <div className="pa-model-call-list">
                  {modelCalls.map((line, index) => <div key={index}>{line}</div>)}
                </div>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}
      {notices.length ? (
        <div className="pa-notices">
          {notices.map((notice, index) => (
            <NoticeBanner
              key={`${index}-${notice.key || notice.title}`}
              notice={notice}
              onAction={(action, item) => model.send_msg({type: "notice", notice: index, ...(notice.key ? {key: notice.key} : {}), action, item})}
            />
          ))}
        </div>
      ) : null}
      {placeholder ? (
        <div className={compact ? "pa-compact" : undefined}><Placeholder text={placeholderText} icon={placeholderIcon}/></div>
      ) : null}
    </>
  )
}
