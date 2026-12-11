"""Compiled MaterialUIComponents that import React and Material UI from the page's bundle."""

from __future__ import annotations

import importlib.metadata
import logging
import os
import pathlib
import typing as t

from bokeh.embed.bundle import extension_dirs
from bokeh.settings import settings as _settings
from panel.config import config
from panel.io.resources import EXTENSION_CDN
from panel.io.state import state
from panel.util import base_version
from panel_material_ui.base import MaterialUIComponent

try:
    from panel.io.proxy import normalize_root_path
except ImportError:
    def normalize_root_path(path: str | None) -> str:
        return (path or "").rstrip("/")

try:
    from panel.io.resources import notebook_extension_url
except ImportError:
    def notebook_extension_url(path: str) -> str | None:
        return None

if t.TYPE_CHECKING:
    from bokeh.document import Document
    from bokeh.model import Model
    from pyviz_comms import Comm

logger = logging.getLogger(__name__)

DIST_PATH = pathlib.Path(__file__).parents[1] / "dist"

try:
    __version__ = importlib.metadata.version("panel-agents")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"
IS_RELEASE = __version__ == base_version(__version__)

CDN_ROOT = os.environ.get("PANEL_AGENTS_CDN_ROOT", "https://cdn.holoviz.org/panel-agents/v")
CDN_BASE = f"{CDN_ROOT}{base_version(__version__)}"
CDN_ENABLED = False

extension_dirs["panel-agents"] = DIST_PATH
if CDN_ENABLED:
    EXTENSION_CDN[DIST_PATH] = CDN_BASE


class CompiledComponent(MaterialUIComponent):
    """A MaterialUIComponent compiled against panel-material-ui's shared bundle.

    In a server session the import map is anchored at the server's root path
    rather than the current pathname's relative prefix, so in-app navigation
    never breaks shim URLs.
    """

    _warned_missing: t.ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: t.Any) -> None:
        super().__init_subclass__(**kwargs)
        bundle = cls.__dict__.get("_bundle")
        if isinstance(bundle, os.PathLike) and not os.path.isfile(bundle):
            if not CompiledComponent._warned_missing:
                CompiledComponent._warned_missing = True
                logger.warning(
                    "panel-agents' compiled component bundles are missing (%s). "
                    "Run `pixi run compile` or `python scripts/compile_components.py` "
                    "in the checkout, or reinstall the package.",
                    os.fspath(bundle),
                )

    @classmethod
    def _bundle_from_cdn(cls, comm: Comm | None = None) -> bool:
        if not CDN_ENABLED or config.autoreload:
            return False
        if comm is None and IS_RELEASE and _settings.resources(default="server") == "cdn":
            return True
        endpoint = notebook_extension_url("static/extensions/panel-agents/") is not None
        return bool((comm or state._is_pyodide) and not (config.inline or endpoint))

    def _get_model(
        self,
        doc: Document,
        root: Model | None = None,
        parent: Model | None = None,
        comm: Comm | None = None,
    ) -> Model:
        model = super()._get_model(doc, root, parent, comm)
        bundle = self._bundle_path
        if bundle is not None and self._bundle_from_cdn(comm):
            model.update(bundle="url", esm=f"{CDN_BASE}/{pathlib.Path(bundle).name}")
        return model

    @classmethod
    def _shared_bundle_url(cls, doc: Document | None, comm: Comm | None) -> str:
        url = super()._shared_bundle_url(doc, comm)
        if "://" in url or url.startswith("/"):
            return url
        if not (doc and doc.session_context and doc.session_context.server_context):
            return url
        path = url.removeprefix("./")
        while path.startswith("../"):
            path = path[3:]
        base = (state.base_url or "/").rstrip("/")
        root = normalize_root_path(state._base_url)
        if root and base != root and not base.startswith(f"{root}/"):
            base = f"{root}{base}"
        return f"{base}/{path}"
