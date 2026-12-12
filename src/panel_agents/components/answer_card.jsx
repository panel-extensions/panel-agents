import {useEffect, useRef, useState} from "react"
import {
  Avatar, Box, Button, Chip, CircularProgress as Spinner, Divider, Icon, ListItemIcon,
  ListItemText, Menu, MenuItem, ToggleButton, ToggleButtonGroup, Tooltip, Typography,
} from "@mui/material"

// Spelled out because a compiled shadow root lacks the document's material-icons class.
const ICON_FONT = {
  fontFamily: "'Material Icons'", fontWeight: "normal", fontStyle: "normal", lineHeight: 1,
  letterSpacing: "normal", textTransform: "none", whiteSpace: "nowrap", wordWrap: "normal",
  direction: "ltr", fontFeatureSettings: "'liga'", WebkitFontSmoothing: "antialiased",
}

// Matches Material UI's "sm" breakpoint, below which the card is always compact.
const PHONE_QUERY = "(max-width: 599.95px)"
const COPY_TIMEOUT = 10000
const DESCRIPTION_DELAY = 1000

const MAIN_SX = {
  textTransform: "none", whiteSpace: "nowrap",
}
const MAIN_SPLIT_SX = {
  ...MAIN_SX, borderTopRightRadius: 0, borderBottomRightRadius: 0,
}
const CARET_SX = {
  minWidth: "32px", px: 0, borderTopLeftRadius: 0, borderBottomLeftRadius: 0,
  borderLeft: "1px solid", borderLeftColor: "primary.dark",
}
const TEXT_SX = {textTransform: "none", color: "text.secondary", whiteSpace: "nowrap"}
const ICON_ONLY_SX = {minWidth: "34px", px: 0.5, color: "text.secondary"}

const TABS_SX = {
  bgcolor: "action.hover",
  borderRadius: "8px",
  p: "2px",
  flex: "none",
  "& .MuiToggleButton-root": {
    textTransform: "none", px: 1.5, py: 0.25, border: 0, borderRadius: "4px !important",
    color: "text.secondary",
  },
  "& .MuiToggleButton-root.Mui-selected": {bgcolor: "primary.main", color: "primary.contrastText"},
  "& .MuiToggleButton-root.Mui-selected:hover": {bgcolor: "primary.dark"},
}

const STATUS_CHIP_SX = {
  height: "24px",
  borderRadius: "999px",
  bgcolor: "color-mix(in srgb, var(--mui-palette-success-main) 14%, transparent)",
  color: "success.main",
  fontWeight: 500,
  cursor: "pointer",
  "& .MuiChip-icon": {color: "inherit", fontSize: "1rem"},
  "&:hover": {bgcolor: "color-mix(in srgb, var(--mui-palette-success-main) 22%, transparent)"},
}

function Tip({title, children}) {
  return (
    <Tooltip title={title} arrow enterDelay={DESCRIPTION_DELAY} enterNextDelay={DESCRIPTION_DELAY}>
      {children}
    </Tooltip>
  )
}

function MIcon({sx, children, ...props}) {
  return <Icon baseClassName="pa-icon" {...props} sx={{...ICON_FONT, ...sx}}>{children}</Icon>
}

// Lets the Panel child view fill the card body's width as a Column would.
function fill(view) {
  if (view == null) {
    return
  }
  const sizing = view.box_sizing()
  const basis = sizing.height != null ? `${sizing.height}px` : "auto"
  const flex = {auto: `0 0 ${basis}`, fixed: `0 0 ${basis}`, fit: "1 1 auto", min: "0 1 auto", max: "1 0 0px"}[sizing.height_policy]
  const align_self = sizing.width_policy === "max" ? "stretch" : sizing.halign
  view.parent_style.replace(":host", {flex, align_self})
  if (sizing.width_policy === "max") {
    view.parent_style.append(":host", {width: "auto"})
  }
}

function usePhone() {
  const [phone, setPhone] = useState(() => window.matchMedia(PHONE_QUERY).matches)
  useEffect(() => {
    const query = window.matchMedia(PHONE_QUERY)
    const update = () => setPhone(query.matches)
    update()
    query.addEventListener("change", update)
    return () => query.removeEventListener("change", update)
  }, [])
  return phone
}

// Keeps each item's index into the full list, which is what Python resolves.
function menuEntries(items, narrow) {
  const entries = []
  items.forEach((item, index) => {
    if (item?.when && (item.when === "narrow") !== narrow) {
      return
    }
    if (item == null && (!entries.length || entries[entries.length - 1].item == null)) {
      return
    }
    entries.push({item, index})
  })
  while (entries.length && entries[entries.length - 1].item == null) {
    entries.pop()
  }
  return entries
}

function MoreMenu({entries, onAction}) {
  const [anchor, setAnchor] = useState(null)
  return (
    <>
      <Tip title="More">
        <Button
          className="pa-answer-card-more"
          aria-label="More"
          aria-haspopup="menu"
          aria-expanded={anchor ? "true" : "false"}
          size="small"
          variant="text"
          sx={ICON_ONLY_SX}
          onClick={(event) => setAnchor(event.currentTarget)}
        >
          <MIcon sx={{fontSize: "1.25rem"}}>more_vert</MIcon>
        </Button>
      </Tip>
      <Menu anchorEl={anchor} open={Boolean(anchor)} onClose={() => setAnchor(null)}>
        {entries.map(({item, index}) => (item == null ? (
          <Divider key={index} />
        ) : (
          <MenuItem key={index} onClick={() => { setAnchor(null); onAction(index) }}>
            {item.icon && <ListItemIcon><MIcon sx={{fontSize: "1.25rem"}}>{item.icon}</MIcon></ListItemIcon>}
            <ListItemText>{item.label}</ListItemText>
          </MenuItem>
        )))}
      </Menu>
    </>
  )
}

function download(text, filename) {
  const url = URL.createObjectURL(new Blob([text], {type: "text/csv"}))
  const link = document.createElement("a")
  link.href = url
  link.download = filename
  document.body.append(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function render({model, view}) {
  const [title] = model.useState("title")
  const [caption] = model.useState("caption")
  const [kind] = model.useState("kind")
  const [icon] = model.useState("icon")
  const [tab, setTab] = model.useState("tab")
  const [tabs] = model.useState("tabs")
  const [compact] = model.useState("compact")
  const [buildsOn] = model.useState("builds_on")
  const [dataHtml] = model.useState("_data_html")
  const [dataFooter] = model.useState("_data_footer")
  const [dataCanExpand] = model.useState("_data_can_expand")
  const [dataExpanded] = model.useState("data_expanded")
  const [sqlHtml] = model.useState("_sql_html")
  const [sql] = model.useState("sql")
  const [sqlMeta] = model.useState("sql_meta")
  const [sqlActionLabel] = model.useState("sql_action_label")
  const [hasData] = model.useState("_has_data")
  const [primaryAction] = model.useState("primary_action")
  const [primaryIcon] = model.useState("primary_icon")
  const [primaryMenu] = model.useState("primary_menu")
  const [primaryMenuTooltip] = model.useState("primary_menu_tooltip")
  const [busy] = model.useState("busy")
  const [statusLabel] = model.useState("status_label")
  const [actions] = model.useState("actions")
  const [more] = model.useState("_more_items")
  const [tabMeta] = model.useState("_tab_meta")
  const phone = usePhone()
  const narrow = compact || phone
  const moreEntries = menuEntries(more, narrow)

  const object = model.get_child("object")
  const footerView = model.get_child("footer_view")
  const overlay = model.get_child("overlay")
  const clipRef = useRef(null)
  const [copiedSql, setCopiedSql] = useState(false)

  useEffect(() => {
    const handler = () => fill(model.object ? view.get_child_view(model.object) : null)
    model.on("lifecycle:update_layout", handler)
    handler()
    return () => model.off("lifecycle:update_layout", handler)
  }, [])
  fill(model.object && tab === kind ? view.get_child_view(model.object) : null)

  useEffect(() => {
    const handler = (msg) => {
      if (msg.type === "copy") {
        const pending = clipRef.current
        clipRef.current = null
        if (pending) {
          clearTimeout(pending.timer)
          if (typeof msg.text === "string") {
            pending.resolve(msg.text)
          } else {
            pending.reject(new Error("No rows to copy"))
          }
        }
      } else if (msg.type === "download") {
        download(msg.text, msg.filename)
      }
    }
    model.on("msg:custom", handler)
    return () => model.off("msg:custom", handler)
  }, [])

  const send = (msg) => model.send_msg(msg)

  const copyData = () => {
    const previous = clipRef.current
    if (previous) {
      clearTimeout(previous.timer)
      previous.reject(new Error("Copy replaced"))
    }
    const text = new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (clipRef.current?.timer === timer) {
          clipRef.current = null
        }
        reject(new Error("Copy timed out"))
      }, COPY_TIMEOUT)
      clipRef.current = {resolve, reject, timer}
    })
    send({type: "copy"})
    if (window.ClipboardItem && navigator.clipboard?.write) {
      const blob = text.then((t) => new Blob([t], {type: "text/plain"}))
      navigator.clipboard.write([new ClipboardItem({"text/plain": blob})]).catch(() => {})
    } else {
      text.then((t) => navigator.clipboard?.writeText(t)).catch(() => {})
    }
  }

  const copySql = () => {
    navigator.clipboard?.writeText(sql).then(() => {
      setCopiedSql(true)
      setTimeout(() => setCopiedSql(false), 1500)
    }, () => {})
  }

  const onMore = (index) => {
    const item = more[index]
    if (item?.do === "copy") {
      copyData()
    } else {
      send({type: "more", index})
    }
  }

  const kindInfo = tabMeta[kind] || tabMeta.chart
  const avatarIcon = icon || kindInfo[1]
  const ownTab = tab === kind

  let body
  if (ownTab && model.object) {
    body = object
  } else if (tab === "sql") {
    body = (
      <>
        <div className="pa-answer-card-sql" style={{margin: "4px 16px 8px 16px"}} dangerouslySetInnerHTML={{__html: sqlHtml}} />
        <Box sx={{display: "flex", alignItems: "center", gap: "8px", m: "0 12px 8px 12px"}}>
          <Button
            className="pa-answer-card-copy-sql"
            size="small"
            variant="text"
            startIcon={<MIcon>{copiedSql ? "check" : "content_copy"}</MIcon>}
            sx={{textTransform: "none"}}
            onClick={copySql}
          >
            {copiedSql ? "Copied" : "Copy SQL"}
          </Button>
          {sqlActionLabel && (
            <Button
              className="pa-answer-card-open-sql"
              size="small"
              variant="text"
              startIcon={<MIcon>open_in_new</MIcon>}
              sx={{textTransform: "none"}}
              onClick={() => send({type: "sql_action"})}
            >
              {sqlActionLabel}
            </Button>
          )}
          <Box sx={{flex: "1 1 auto"}} />
          {sqlMeta && (
            <Typography className="pa-answer-card-sql-meta" variant="caption" sx={{color: "text.secondary"}}>
              {sqlMeta}
            </Typography>
          )}
        </Box>
      </>
    )
  } else if (hasData) {
    body = (
      <div className="pa-answer-card-data" style={{margin: "0 8px 4px 8px"}}>
        <div dangerouslySetInnerHTML={{__html: dataHtml}} />
        {dataFooter && (
          <div className="pa-answer-table-foot">
            <span className="pa-answer-table-foot-text">{dataFooter}</span>
            {dataCanExpand && (
              <Button
                className="pa-answer-table-toggle"
                size="small"
                variant="text"
                sx={{textTransform: "none", minWidth: 0, py: 0, px: 0.75, fontSize: "0.75rem", lineHeight: 1.5}}
                onClick={() => send({type: "toggle_data"})}
              >
                {dataExpanded ? "Show less" : "Show more"}
              </Button>
            )}
          </div>
        )}
      </div>
    )
  } else {
    body = (
      <Typography variant="body2" sx={{color: "text.secondary", m: "8px 16px"}}>
        No rows to show yet.
      </Typography>
    )
  }

  const showTabs = tabs.length > 1 && !narrow
  const showFooter = Boolean(
    primaryAction || statusLabel || model.footer_view || actions.length || (hasData && !narrow) || moreEntries.length || model.overlay
  )

  return (
    <div className="pa-answer-card-inner">
      <div className="pa-answer-card-header">
        <Avatar
          variant="rounded"
          alt={kindInfo[0]}
          sx={{bgcolor: "action.hover", color: "primary.main", width: 32, height: 32, mt: "2px", mr: "2px", flex: "none"}}
        >
          <MIcon sx={{fontSize: "1.25rem"}}>{avatarIcon}</MIcon>
        </Avatar>
        <div className="pa-answer-card-heading">
          {title && (
            <Typography className="pa-answer-card-title" variant="subtitle1" sx={{fontWeight: 500, lineHeight: 1.3}}>
              {title}
            </Typography>
          )}
          {caption && (
            <Typography className="pa-answer-card-caption" variant="caption" sx={{color: "text.secondary"}}>
              {caption}
            </Typography>
          )}
          {buildsOn && (
            <Button
              className="pa-answer-card-builds-on"
              size="small"
              variant="text"
              startIcon={<MIcon>subdirectory_arrow_right</MIcon>}
              sx={{textTransform: "none", justifyContent: "flex-start", py: 0, ml: -0.5, mt: "2px", alignSelf: "flex-start"}}
              onClick={() => send({type: "builds_on"})}
            >
              {`Builds on ${buildsOn}`}
            </Button>
          )}
        </div>
        {showTabs && (
          <ToggleButtonGroup
            className="pa-answer-card-tabs"
            exclusive
            size="small"
            value={tab}
            onChange={(_event, value) => { if (value != null) { setTab(value) } }}
            sx={TABS_SX}
          >
            {tabs.map((key) => (
              <ToggleButton key={key} value={key}>{(tabMeta[key] || [key])[0]}</ToggleButton>
            ))}
          </ToggleButtonGroup>
        )}
      </div>
      <div className="pa-answer-card-body">{body}</div>
      {showFooter && (
        <div className="pa-answer-card-footer">
          {primaryAction && (
            <span className="pa-answer-card-primary-group">
              <Button
                className="pa-answer-card-primary"
                variant="contained"
                size="small"
                disabled={busy}
                startIcon={busy ? <Spinner size={16} color="inherit" /> : (primaryIcon ? <MIcon>{primaryIcon}</MIcon> : undefined)}
                sx={primaryMenu ? MAIN_SPLIT_SX : MAIN_SX}
                onClick={() => send({type: "primary"})}
              >
                {primaryAction}
              </Button>
              {primaryMenu && (
                <Tip title={primaryMenuTooltip || "More options"}>
                  <Button
                    className="pa-answer-card-primary-menu"
                    aria-label={primaryMenuTooltip || "More options"}
                    variant="contained"
                    size="small"
                    sx={CARET_SX}
                    onClick={() => send({type: "primary_menu"})}
                  >
                    <MIcon sx={{fontSize: "1.25rem"}}>arrow_drop_down</MIcon>
                  </Button>
                </Tip>
              )}
            </span>
          )}
          {statusLabel && (
            <Chip
              className="pa-answer-card-status"
              label={statusLabel}
              icon={<MIcon>check</MIcon>}
              size="small"
              onClick={() => send({type: "status"})}
              sx={{...STATUS_CHIP_SX, ml: primaryAction ? 1 : 0}}
            />
          )}
          <Box sx={{flex: "1 1 auto"}} />
          {footerView}
          {actions.map((action) => (
            narrow && action.icon ? (
              <Tip key={action.id} title={action.tooltip || action.label}>
                <Button
                  className="pa-answer-card-action"
                  data-action={action.id}
                  aria-label={action.label}
                  size="small"
                  variant="text"
                  sx={ICON_ONLY_SX}
                  onClick={() => send({type: "action", action: action.id})}
                >
                  <MIcon sx={{fontSize: "1.25rem"}}>{action.icon}</MIcon>
                </Button>
              </Tip>
            ) : (
              <Button
                key={action.id}
                className="pa-answer-card-action"
                data-action={action.id}
                size="small"
                variant="text"
                startIcon={action.icon ? <MIcon>{action.icon}</MIcon> : undefined}
                sx={TEXT_SX}
                onClick={() => send({type: "action", action: action.id})}
              >
                {action.label}
              </Button>
            )
          ))}
          {hasData && !narrow && (
            <>
              <Tip title="Copy data">
                <Button
                  className="pa-answer-card-copy"
                  aria-label="Copy data"
                  size="small"
                  variant="text"
                  sx={ICON_ONLY_SX}
                  onClick={copyData}
                >
                  <MIcon sx={{fontSize: "1.25rem"}}>content_copy</MIcon>
                </Button>
              </Tip>
              <Tip title="Download CSV">
                <Button
                  className="pa-answer-card-download"
                  aria-label="Download CSV"
                  size="small"
                  variant="text"
                  sx={ICON_ONLY_SX}
                  onClick={() => send({type: "download"})}
                >
                  <MIcon sx={{fontSize: "1.25rem"}}>download</MIcon>
                </Button>
              </Tip>
            </>
          )}
          {moreEntries.length > 0 && <MoreMenu entries={moreEntries} onAction={onMore} />}
          <span className="pa-answer-card-overlays">{overlay}</span>
        </div>
      )}
    </div>
  )
}
