"""Import-map anchoring of compiled components' shared bundle URL."""

from types import SimpleNamespace

import pytest
from panel_material_ui.base import MaterialUIComponent

from panel_agents.components import _compiled
from panel_agents.components._compiled import CompiledComponent

SESSION_DOC = SimpleNamespace(session_context=SimpleNamespace(server_context=object()))

BUNDLE = "static/extensions/panel-material-ui/panel-material-ui.bundle.js?abc"


@pytest.fixture
def bundle_url(monkeypatch):
    def configure(url, base_url="/", root="/"):
        monkeypatch.setattr(
            MaterialUIComponent, "_shared_bundle_url", classmethod(lambda cls, doc, comm: url)
        )
        monkeypatch.setattr(_compiled, "state", SimpleNamespace(base_url=base_url, _base_url=root))

    return configure


@pytest.mark.parametrize("url", [f"./{BUNDLE}", f"../{BUNDLE}", f"../../../{BUNDLE}", BUNDLE])
def test_relative_url_is_anchored_at_server_root(bundle_url, url):
    bundle_url(url)

    assert CompiledComponent._shared_bundle_url(SESSION_DOC, None) == f"/{BUNDLE}"


def test_prefix_is_kept(bundle_url):
    bundle_url(f"../{BUNDLE}", base_url="/app/", root="/app/")

    assert CompiledComponent._shared_bundle_url(SESSION_DOC, None) == f"/app/{BUNDLE}"


def test_root_path_already_in_base_url_is_not_repeated(bundle_url):
    bundle_url(f"./{BUNDLE}", base_url="/root/proxy/", root="/root")

    assert CompiledComponent._shared_bundle_url(SESSION_DOC, None) == f"/root/proxy/{BUNDLE}"


def test_root_path_is_prepended_to_a_session_base_url(bundle_url):
    bundle_url(f"./{BUNDLE}", base_url="/proxy/", root="/root/")

    assert CompiledComponent._shared_bundle_url(SESSION_DOC, None) == f"/root/proxy/{BUNDLE}"


@pytest.mark.parametrize("url", [f"https://cdn.example.org/{BUNDLE}", f"/{BUNDLE}"])
def test_absolute_url_is_untouched(bundle_url, url):
    bundle_url(url, base_url="/app/", root="/app/")

    assert CompiledComponent._shared_bundle_url(SESSION_DOC, None) == url


@pytest.mark.parametrize(
    "doc",
    [None, SimpleNamespace(session_context=None), SimpleNamespace(session_context=SimpleNamespace(server_context=None))],
)
def test_notebook_and_comm_urls_are_untouched(bundle_url, doc):
    bundle_url(f"./{BUNDLE}", base_url="/app/", root="/app/")

    assert CompiledComponent._shared_bundle_url(doc, object()) == f"./{BUNDLE}"


def test_missing_bundle_warns_once(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(CompiledComponent, "_warned_missing", False)
    missing = tmp_path / "DoesNotExist.bundle.js"

    with caplog.at_level("WARNING", logger="panel_agents.components._compiled"):
        class _FirstMissing(CompiledComponent):
            _bundle = missing

        class _SecondMissing(CompiledComponent):
            _bundle = missing

    warnings = [r for r in caplog.records if "compiled component bundles are missing" in r.message]
    assert len(warnings) == 1
    assert str(missing) in warnings[0].message
