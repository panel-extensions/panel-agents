import {useState} from "react"
import {Button, IconButton, Menu, MenuItem, Tooltip} from "@mui/material"

const NOTICE_ICONS = {info: "info", warning: "warning_amber", error: "error_outline"}

const MAX_ACTIONS = 2

const CSS = `
:host { width: 100%; }
.pa-icon { font-family: 'Material Icons', 'Material Symbols Outlined'; font-weight: normal; font-style: normal;
  line-height: 1; letter-spacing: normal; text-transform: none; white-space: nowrap; direction: ltr;
  font-feature-settings: 'liga'; -webkit-font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased; }
.pa-ns { container-type: inline-size; width: 100%; box-sizing: border-box; display: flex; flex-direction: column;
  font-size: 0.875rem; color: var(--mui-palette-text-primary);
  --pa-ns-paper: var(--mui-palette-background-paper); --pa-ns-line: var(--mui-palette-divider); }
.pa-ns-rows { display: flex; flex-direction: column; }
.pa-ns-rows.scroll { max-height: 40vh; overflow-y: auto; }
.pa-ns-row { position: relative; box-sizing: border-box; background: var(--pa-ns-paper);
  border: 1px solid var(--pa-ns-line); border-bottom: 0; padding: 6px 6px 6px 12px; }
.pa-ns-row.sev-warning { --pa-ns-tint: var(--mui-palette-warning-main); }
.pa-ns-row.sev-error { --pa-ns-tint: var(--mui-palette-error-main); }
.pa-ns-row.sev-warning, .pa-ns-row.sev-error {
  background: color-mix(in srgb, var(--pa-ns-tint) 9%, var(--pa-ns-paper));
  border-color: color-mix(in srgb, var(--pa-ns-tint) 35%, var(--pa-ns-line)); }
.pa-ns-main { display: flex; align-items: center; gap: 10px; min-height: 30px; }
.pa-ns-icon { font-size: 20px; flex: none; color: var(--mui-palette-text-secondary); }
.pa-ns-row.sev-info .pa-ns-icon { color: var(--mui-palette-info-main); }
.pa-ns-row.sev-warning .pa-ns-icon { color: var(--mui-palette-warning-main); }
.pa-ns-row.sev-error .pa-ns-icon { color: var(--mui-palette-error-main); }
.pa-ns-text { flex: 1 1 auto; min-width: 0; display: flex; align-items: baseline; gap: 8px; white-space: nowrap; }
.pa-ns-title { font-weight: 500; overflow: hidden; text-overflow: ellipsis; flex: 0 1 auto; min-width: 0; }
.pa-ns-desc { color: var(--mui-palette-text-secondary); overflow: hidden; text-overflow: ellipsis; flex: 1 1 0;
  min-width: 0; font-size: 0.8125rem; }
.pa-ns-actions { display: flex; align-items: center; gap: 4px; flex: none; }
.pa-ns-actions .MuiButton-root { text-transform: none; white-space: nowrap; padding-top: 2px; padding-bottom: 2px; }
.pa-ns-under { display: none; }
.pa-ns-close { flex: none; }
.pa-ns-details { position: relative; margin: 4px 0 2px 30px; }
.pa-ns-details pre { margin: 0; padding-right: 36px; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 160px;
  overflow: auto; font-family: monospace; font-size: 0.8125rem; color: var(--mui-palette-text-secondary); }
.pa-ns-more { display: flex; align-items: center; gap: 8px; box-sizing: border-box; background: var(--pa-ns-paper);
  border: 1px solid var(--pa-ns-line); border-bottom: 0; padding: 2px 6px 2px 12px; min-height: 34px;
  color: var(--mui-palette-text-secondary); font-size: 0.8125rem; }
.pa-ns-more b { color: var(--mui-palette-text-primary); font-weight: 500; }
.pa-ns-more-text { flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pa-ns-dots { display: flex; gap: 3px; flex: none; }
.pa-ns-dot { display: block; width: 7px; height: 7px; border-radius: 50%; background: var(--mui-palette-text-secondary); }
.pa-ns-dot.sev-info { background: var(--mui-palette-info-main); }
.pa-ns-dot.sev-warning { background: var(--mui-palette-warning-main); }
.pa-ns-dot.sev-error { background: var(--mui-palette-error-main); }
.pa-ns-more .MuiButton-root { text-transform: none; flex: none; }

/* attached: one card on top of the composer, its last row tucked under the composer's top edge */
.pa-ns.attached > :first-child, .pa-ns.attached .pa-ns-rows > :first-child { border-top-left-radius: 14px; border-top-right-radius: 14px; }
.pa-ns.attached .pa-ns-rows > * + * { border-top-color: color-mix(in srgb, var(--pa-ns-line) 55%, transparent); }
.pa-ns.attached .pa-ns-more { border-top-color: color-mix(in srgb, var(--pa-ns-line) 55%, transparent); }
.pa-ns.attached > .pa-ns-more, .pa-ns.attached > .pa-ns-rows:last-child > :last-child { padding-bottom: 20px; }

/* detached: separate floating cards */
.pa-ns.detached { gap: 8px; position: absolute; bottom: 0; left: 0; transform: translateX(-50%);
  width: min(640px, calc(100vw - 32px)); }
.pa-ns.detached .pa-ns-rows { gap: 8px; }
.pa-ns.detached .pa-ns-row, .pa-ns.detached .pa-ns-more { border-bottom: 1px solid var(--pa-ns-line); border-radius: 12px;
  box-shadow: var(--mui-shadows-4); }
.pa-ns.detached .pa-ns-row.sev-warning, .pa-ns.detached .pa-ns-row.sev-error {
  border-bottom-color: color-mix(in srgb, var(--pa-ns-tint) 35%, var(--pa-ns-line)); }

/* narrow: the description gives way and actions wrap under the title */
@container (max-width: 480px) {
  .pa-ns-row.has-actions .pa-ns-main .pa-ns-actions { display: none; }
  .pa-ns-row.has-actions .pa-ns-under { display: flex; flex-wrap: wrap; margin: 0 0 2px 30px; }
}
@container (max-width: 400px) {
  .pa-ns-desc { display: none; }
}
`

function Icon({name, className = ""}) {
  return <span className={`pa-icon ${className}`} aria-hidden="true">{name}</span>
}

function ActionButton({action, primary, onClick}) {
  const [anchor, setAnchor] = useState(null)
  const button = (
    <Button
      className="pa-ns-action"
      size="small"
      variant={action.variant || (primary ? "contained" : "text")}
      disableElevation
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

function OverflowMenu({actions, onAction}) {
  const [anchor, setAnchor] = useState(null)
  return (
    <>
      <IconButton className="pa-ns-overflow" size="small" aria-label="More actions" onClick={(e) => setAnchor(e.currentTarget)}>
        <Icon name="more_vert"/>
      </IconButton>
      <Menu anchorEl={anchor} open={Boolean(anchor)} onClose={() => setAnchor(null)}>
        {actions.map(({action, index}) => (action.menu?.length ? action.menu.map((item, sub) => (
          <MenuItem key={`${index}-${sub}`} onClick={() => { setAnchor(null); onAction(index, sub) }}>
            {`${action.label}: ${item}`}
          </MenuItem>
        )) : (
          <MenuItem key={index} onClick={() => { setAnchor(null); onAction(index, null) }}>{action.label}</MenuItem>
        )))}
      </Menu>
    </>
  )
}

function Actions({notice, onAction}) {
  const all = (notice.actions || []).map((action, index) => ({action, index}))
  const shown = all.slice(0, MAX_ACTIONS)
  const rest = all.slice(MAX_ACTIONS)
  return (
    <div className="pa-ns-actions">
      {shown.map(({action, index}) => (
        <ActionButton key={index} action={action} primary={index === 0} onClick={(item) => onAction(index, item)}/>
      ))}
      {rest.length ? <OverflowMenu actions={rest} onAction={onAction}/> : null}
    </div>
  )
}

function Row({notice, send}) {
  const [details, setDetails] = useState(false)
  const iconName = notice.icon || NOTICE_ICONS[notice.severity] || "info"
  const hasActions = Boolean(notice.actions?.length)
  const onAction = (index, item) => {
    if (notice.actions[index]?.details) {
      setDetails(!details)
    } else {
      send({type: "action", action: index, item})
    }
  }
  const full = notice.text ? `${notice.title}: ${notice.text}` : notice.title
  return (
    <div
      className={`pa-ns-row sev-${notice.severity}${hasActions ? " has-actions" : ""}`}
      role={notice.severity === "error" ? "alert" : "status"}
      data-id={notice.id}
      data-group={notice.group}
    >
      <div className="pa-ns-main">
        <Icon name={iconName} className="pa-ns-icon"/>
        <Tooltip title={full} enterDelay={600} enterNextDelay={600}>
          <div className="pa-ns-text">
            <span className="pa-ns-title">{notice.title}</span>
            {notice.text ? <span className="pa-ns-desc">{notice.text}</span> : null}
          </div>
        </Tooltip>
        {hasActions ? <Actions notice={notice} onAction={onAction}/> : null}
        {notice.dismissible ? (
          <IconButton className="pa-ns-close" size="small" aria-label={`Dismiss: ${notice.title}`} onClick={() => send({type: "dismiss"})}>
            <Icon name="close" className=""/>
          </IconButton>
        ) : null}
      </div>
      {hasActions ? <div className="pa-ns-under"><Actions notice={notice} onAction={onAction}/></div> : null}
      {details && notice.details ? (
        <div className="pa-ns-details"><pre>{notice.details}</pre></div>
      ) : null}
    </div>
  )
}

export function render({model}) {
  const [items] = model.useState("items")
  const [maxVisible] = model.useState("max_visible")
  const [expanded, setExpanded] = model.useState("expanded")
  const [placement] = model.useState("placement")

  const limit = Math.max(1, maxVisible || 1)
  const overflow = items.length > limit
  const visible = overflow && !expanded ? items.slice(0, limit) : items
  const hidden = overflow ? items.slice(limit) : []

  if (!items.length) {
    return <style>{CSS}</style>
  }
  return (
    <>
      <style>{CSS}</style>
      <div className={`pa-ns ${placement}`} role="region" aria-label="Notices">
        <div className={`pa-ns-rows${expanded && overflow ? " scroll" : ""}`}>
          {visible.map((notice) => (
            <Row
              key={notice.id}
              notice={notice}
              send={(msg) => model.send_msg({...msg, id: notice.id, title: notice.title})}
            />
          ))}
        </div>
        {overflow ? (
          <div className="pa-ns-more">
            {expanded ? (
              <span className="pa-ns-more-text">{`${items.length} notices`}</span>
            ) : (
              <>
                <span className="pa-ns-dots" aria-hidden="true">
                  {hidden.map((notice) => <span key={notice.id} className={`pa-ns-dot sev-${notice.severity}`}/>)}
                </span>
                <span className="pa-ns-more-text"><b>{`${hidden.length} more`}</b>{` · ${hidden[0].title}`}</span>
              </>
            )}
            <Button
              className="pa-ns-toggle"
              size="small"
              variant="text"
              aria-expanded={expanded}
              endIcon={<Icon name={expanded ? "expand_more" : "expand_less"}/>}
              onClick={() => setExpanded(!expanded)}
            >
              {expanded ? "Show fewer" : "Show"}
            </Button>
          </div>
        ) : null}
      </div>
    </>
  )
}
