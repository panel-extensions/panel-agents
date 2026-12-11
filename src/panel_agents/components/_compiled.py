"""Compiled MaterialUIComponents that import React and Material UI from the page's bundle."""

from __future__ import annotations

import logging
import os
import pathlib
import typing as t

from bokeh.embed.bundle import extension_dirs
from panel.io.proxy import normalize_root_path
from panel.io.state import state
from panel_material_ui.base import MaterialUIComponent

if t.TYPE_CHECKING:
    from bokeh.document import Document
    from pyviz_comms import Comm

logger = logging.getLogger(__name__)

DIST_PATH = pathlib.Path(__file__).parents[1] / "dist"

extension_dirs["panel-agents"] = DIST_PATH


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
