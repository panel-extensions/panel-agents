"""Compile panel-agents' component bundles when a wheel, sdist or editable install is built."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import typing as t

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

BASE_DIR = pathlib.Path(__file__).parent


def load_compiler():
    """Import ``scripts/compile_components.py``, which the sdist ships too."""
    path = BASE_DIR / "scripts" / "compile_components.py"
    spec = importlib.util.spec_from_file_location("_panel_agents_compile", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def skip_compile() -> bool:
    """Whether ``PANEL_AGENTS_SKIP_COMPILE`` asks to package the bundles as they are."""
    value = os.environ.get("PANEL_AGENTS_SKIP_COMPILE", "")
    return value.strip().lower() not in ("", "0", "false", "no")


class BuildHook(BuildHookInterface):
    """Compiles the bundles whose source changed before hatch collects the files."""

    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, t.Any]) -> None:
        if self.target_name not in ("wheel", "sdist"):
            return
        compiler = load_compiler()
        # Skipping is for rebuilds from an sdist, which ships the bundles, in an
        # environment without esbuild, such as a conda recipe.
        if not skip_compile() and compiler.stale():
            self.app.display_info("[panel-agents] Compiling component bundles")
            compiler.main()
        if missing := compiler.missing():
            raise RuntimeError(
                f"panel-agents' component bundles are missing ({', '.join(missing)}). "
                "PANEL_AGENTS_SKIP_COMPILE only works for a build from an sdist, which ships "
                "them; otherwise put esbuild on the PATH and unset PANEL_AGENTS_SKIP_COMPILE."
            )
