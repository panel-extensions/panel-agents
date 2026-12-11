"""Build-time bundle compilation and hatch hook tests."""

import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest

from panel_agents.components import AnswerCard, StepList
from panel_agents.components._compiled import CompiledComponent

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compiler = _load("_test_panel_agents_compile", ROOT / "scripts" / "compile_components.py")


def _compiled_components() -> dict[str, type[CompiledComponent]]:
    # Import both modules so every CompiledComponent subclass is registered.
    assert AnswerCard and StepList
    found: dict[str, type[CompiledComponent]] = {}

    def walk(cls):
        for sub in cls.__subclasses__():
            if sub.__module__.startswith("panel_agents."):
                found[sub.__name__] = sub
            walk(sub)

    walk(CompiledComponent)
    return found


@pytest.fixture
def package(tmp_path, monkeypatch):
    for source in compiler.COMPONENTS.values():
        target = tmp_path / source
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((compiler.PACKAGE / source).read_bytes())
    (tmp_path / compiler.DIST).mkdir()
    monkeypatch.setattr(compiler, "PACKAGE", tmp_path)
    return tmp_path


def test_every_compiled_component_is_listed():
    components = _compiled_components()

    assert sorted(components) == sorted(compiler.COMPONENTS)
    for name, cls in components.items():
        assert (
            compiler.source_path(name)
            == pathlib.Path(sys.modules[cls.__module__].__file__).parent / cls._esm
        )
        assert compiler.bundle_path(name) == pathlib.Path(cls._bundle)


@pytest.mark.parametrize("name", sorted(compiler.COMPONENTS))
def test_stand_in_renders_identically_to_component(name):
    cls = _compiled_components()[name]
    stand_in = compiler.stand_in(name)

    assert stand_in._render_esm("compiling") == cls._render_esm("compiling")
    assert stand_in._exports__ == cls._exports__
    assert stand_in._esm_externals == cls._esm_externals


def test_every_bundle_is_current():
    assert compiler.stale() == [], "Recompile with `pixi run compile`"


@pytest.mark.parametrize("name", sorted(compiler.COMPONENTS))
def test_bundle_keeps_react_and_mui_external(name):
    bundle = compiler.bundle_path(name).read_text(encoding="utf-8")

    assert len(bundle) < 30_000
    assert "useSyncExternalStore" not in bundle
    assert 'from"react"' in bundle.replace(" ", "")
    assert 'from"@mui/material"' in bundle.replace(" ", "")


def test_missing_or_outdated_bundle_is_stale(package):
    for name in compiler.COMPONENTS:
        compiler.bundle_path(name).write_text(f"{compiler.header(name)}\nexport default {{}}\n")
    assert compiler.stale() == []

    compiler.bundle_path("AnswerCard").unlink()
    source = compiler.source_path("StepList")
    source.write_text(source.read_text() + "\n// changed\n")

    assert sorted(compiler.stale()) == ["AnswerCard", "StepList"]


def test_line_endings_do_not_make_bundle_stale(package):
    source = compiler.source_path("StepList")
    lf = source.read_bytes().replace(b"\r\n", b"\n")
    source.write_bytes(lf)
    compiler.bundle_path("StepList").write_text(f"{compiler.header('StepList')}\n")
    source.write_bytes(lf.replace(b"\n", b"\r\n"))

    assert "StepList" not in compiler.stale()


def test_new_externals_invalidate_all_bundles(package, monkeypatch):
    for name in compiler.COMPONENTS:
        compiler.bundle_path(name).write_text(f"{compiler.header(name)}\n")
    externals = compiler.externals()
    monkeypatch.setattr(compiler, "externals", lambda: [*externals, "react-new"])

    assert sorted(compiler.stale()) == sorted(compiler.COMPONENTS)


def test_npx_uses_pinned_esbuild(monkeypatch):
    monkeypatch.setattr(compiler.shutil, "which", lambda cmd: "/bin/npx" if cmd == "npx" else None)

    assert compiler.esbuild() == ["/bin/npx", "--yes", f"esbuild@{compiler.ESBUILD_VERSION}"]


@pytest.mark.parametrize(("found", "warns"), [(compiler.ESBUILD_VERSION, False), ("0.25.4", True)])
def test_esbuild_on_path_warns_when_not_pinned_version(monkeypatch, capsys, found, warns):
    monkeypatch.setattr(compiler.shutil, "which", lambda cmd: "/bin/esbuild" if cmd == "esbuild" else None)
    monkeypatch.setattr(compiler.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=f"{found}\n"))

    assert compiler.esbuild() == ["esbuild"]
    assert ("esbuild 0.25.4 from the PATH" in capsys.readouterr().err) is warns


def test_pixi_pins_same_esbuild_version():
    pins = [
        line.strip()
        for line in (ROOT / "pixi.toml").read_text().splitlines()
        if line.strip().startswith("esbuild")
    ]

    assert pins == [f'esbuild = "=={compiler.ESBUILD_VERSION}"']


def test_missing_esbuild_and_npx_explains_fix(monkeypatch):
    monkeypatch.setattr(compiler.shutil, "which", lambda cmd: None)

    with pytest.raises(RuntimeError, match="needs esbuild or npx"):
        compiler.esbuild()


def _hook(target_name: str):
    hatch_build = _load("_test_panel_agents_hatch_build", ROOT / "hatch_build.py")
    app = SimpleNamespace(display_info=lambda message: None)
    hook = hatch_build.BuildHook(str(ROOT), {}, None, None, str(ROOT / "dist"), target_name, app)
    return hatch_build, hook


@pytest.mark.parametrize("target_name", ["wheel", "sdist"])
def test_hook_compiles_stale_bundles(target_name, monkeypatch):
    calls = []
    hatch_build, hook = _hook(target_name)
    fake = SimpleNamespace(stale=lambda: ["StepList"], main=lambda: calls.append("main"), missing=list)
    monkeypatch.setattr(hatch_build, "load_compiler", lambda: fake)
    monkeypatch.delenv("PANEL_AGENTS_SKIP_COMPILE", raising=False)

    hook.initialize("standard", {})

    assert calls == ["main"]


def test_hook_leaves_current_bundles_alone(monkeypatch):
    calls = []
    hatch_build, hook = _hook("wheel")
    fake = SimpleNamespace(stale=list, main=lambda: calls.append("main"), missing=list)
    monkeypatch.setattr(hatch_build, "load_compiler", lambda: fake)
    monkeypatch.delenv("PANEL_AGENTS_SKIP_COMPILE", raising=False)

    hook.initialize("editable", {})

    assert calls == []


@pytest.mark.parametrize("value", ["1", "true", "yes"])
def test_hook_skips_compiling_when_requested(value, monkeypatch):
    hatch_build, hook = _hook("wheel")
    fake = SimpleNamespace(stale=lambda: pytest.fail("should not check stale"), main=None, missing=list)
    monkeypatch.setattr(hatch_build, "load_compiler", lambda: fake)
    monkeypatch.setenv("PANEL_AGENTS_SKIP_COMPILE", value)

    hook.initialize("standard", {})


@pytest.mark.parametrize("value", ["", "0", "false", "no"])
def test_hook_compiles_on_falsy_skip_value(value, monkeypatch):
    calls = []
    hatch_build, hook = _hook("wheel")
    fake = SimpleNamespace(stale=lambda: ["StepList"], main=lambda: calls.append("main"), missing=list)
    monkeypatch.setattr(hatch_build, "load_compiler", lambda: fake)
    monkeypatch.setenv("PANEL_AGENTS_SKIP_COMPILE", value)

    hook.initialize("standard", {})

    assert calls == ["main"]


@pytest.mark.parametrize("skip", ["1", ""])
def test_hook_refuses_to_package_with_missing_bundles(skip, monkeypatch):
    hatch_build, hook = _hook("sdist")
    fake = SimpleNamespace(stale=list, main=None, missing=lambda: ["StepList"])
    monkeypatch.setattr(hatch_build, "load_compiler", lambda: fake)
    monkeypatch.setenv("PANEL_AGENTS_SKIP_COMPILE", skip)

    with pytest.raises(RuntimeError, match=r"missing \(StepList\)"):
        hook.initialize("standard", {})
