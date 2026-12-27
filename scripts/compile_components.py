"""Compile panel-agents' MaterialUIComponents into bundles that share React and Material UI.

Each bundle imports React and Material UI through the import map from the
panel-material-ui bundle the rest of the page loads, so it stays a few
kilobytes and follows the page's theme.

The bundles are not checked in: the build hook in ``hatch_build.py`` runs
this for every wheel, sdist and editable install, and only recompiles the
bundles whose source changed. Needs ``esbuild`` (or ``npx``, which runs the
pinned ``ESBUILD_VERSION``) on the PATH and a panel-material-ui whose
``MaterialUIComponent`` exposes ``_esm_externals``. An ``esbuild`` on the PATH
is used whatever its version, with a warning when it is not the pinned one.

    python scripts/compile_components.py          # stale bundles only
    python scripts/compile_components.py --force  # every bundle
"""

from __future__ import annotations

import hashlib
import pathlib
import shutil
import subprocess
import sys
import tempfile
import types

PACKAGE = pathlib.Path(__file__).resolve().parents[1] / "src" / "panel_agents"

DIST = "dist"

ESBUILD_VERSION = "0.28.1"

COMPONENTS = {
    "AnswerCard": "components/answer_card.jsx",
    "StepList": "components/step_list.jsx",
    "NoticeStack": "components/notice_stack.jsx",
}


def source_path(name: str) -> pathlib.Path:
    """Return the path of the source *name* is compiled from."""
    return PACKAGE / COMPONENTS[name]


def bundle_path(name: str) -> pathlib.Path:
    """Return the path of *name*'s bundle."""
    return PACKAGE / DIST / f"{name}.bundle.js"


def externals() -> list[str]:
    """Return the modules a bundle imports from the panel-material-ui bundle."""
    from panel_material_ui.base import MaterialUIComponent

    return list(MaterialUIComponent._esm_externals)


def source_hash(path: pathlib.Path) -> str:
    """Return the hash a bundle compiled from *path* records.

    Covers panel-material-ui's externals too, and normalizes line endings so
    checkouts with ``core.autocrlf`` produce the same hash.
    """
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n"))
    digest.update("\n".join(externals()).encode())
    return digest.hexdigest()[:16]


def header(name: str) -> str:
    """Return the first line of *name*'s bundle when it is current."""
    return f"// source {source_hash(source_path(name))}"


def missing() -> list[str]:
    """Return the components that have no bundle."""
    return [name for name in COMPONENTS if not bundle_path(name).is_file()]


def stale() -> list[str]:
    """Return the components whose bundle is missing or was compiled from another source."""
    names = []
    for name in COMPONENTS:
        bundle = bundle_path(name)
        if not bundle.is_file():
            names.append(name)
            continue
        with bundle.open(encoding="utf-8") as f:
            if f.readline().rstrip("\n") != header(name):
                names.append(name)
    return names


def stand_in(name: str):
    """Return a MaterialUIComponent that renders *name*'s source without importing panel_agents."""
    from panel_material_ui.base import MaterialUIComponent

    source = source_path(name)
    module = types.ModuleType(f"_panel_agents_build.{name}")
    module.__file__ = str(source.parent / "__init__.py")
    sys.modules[module.__name__] = module
    return type(name, (MaterialUIComponent,), {"__module__": module.__name__, "_esm": source.name})


def esbuild() -> list[str]:
    """Return the command that runs esbuild."""
    if shutil.which("esbuild"):
        found = subprocess.run(["esbuild", "--version"], capture_output=True, text=True, check=False).stdout.strip()
        if found != ESBUILD_VERSION:
            sys.stderr.write(
                f"warning: compiling with esbuild {found or '(unknown version)'} from the PATH; "
                f"the bundles are pinned to {ESBUILD_VERSION}.\n"
            )
        return ["esbuild"]
    if npx := shutil.which("npx"):
        return [npx, "--yes", f"esbuild@{ESBUILD_VERSION}"]
    raise RuntimeError(
        "Compiling panel-agents' components needs esbuild or npx on the PATH. "
        "Install esbuild, or build from an sdist, which ships the bundles."
    )


def compile_component(name: str) -> pathlib.Path:
    """Compile *name* into ``dist`` and return the bundle's path."""
    from panel.io.compile import generate_index

    cls = stand_in(name)
    external_flags = [
        f"--external:{e}*" if e.endswith("/") else f"--external:{e}" for e in cls._esm_externals
    ]
    command = esbuild()
    with tempfile.TemporaryDirectory() as tmp:
        build = pathlib.Path(tmp)
        (build / f"{name}.jsx").write_text(cls._render_esm("compiling"), encoding="utf-8")
        index = generate_index(f'import {name} from "./{name}"\n', [name], cls._exports__)
        (build / "index.js").write_text(index, encoding="utf-8")
        subprocess.run(
            [
                *command,
                "index.js",
                "--bundle",
                "--format=esm",
                "--minify",
                "--loader:.js=jsx",
                f"--outfile={name}.bundle.js",
                *external_flags,
            ],
            cwd=build,
            check=True,
        )
        bundle = (build / f"{name}.bundle.js").read_text(encoding="utf-8")
    out = bundle_path(name)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"{header(name)}\n{bundle}", encoding="utf-8", newline="\n")
    return out


def main(force: bool = False) -> list[pathlib.Path]:
    """Compile the components whose bundle is stale, or all of them with *force*."""
    outs = []
    for name in COMPONENTS if force else stale():
        out = compile_component(name)
        sys.stdout.write(f"{out}: {out.stat().st_size:,} bytes\n")
        outs.append(out)
    return outs


if __name__ == "__main__":
    try:
        main(force="--force" in sys.argv[1:])
    except RuntimeError as e:
        sys.exit(str(e))
