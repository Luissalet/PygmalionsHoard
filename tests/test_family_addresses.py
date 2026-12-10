"""Family addresses of the studio's work: the manifest patterns checked by the Hub's own resolver (the host declares the
ones of the evaluation module it hosts) and the page routes that open a job, a model, an artifact or a run by id."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HUB = Path(os.environ.get("HOARD_HUB_DIR") or ROOT.parent / "Hoard Hub")
GUEST = ROOT / "compatibility" / "galton" / "faustus-plugin.json"

# (uri, locator, path expected under the host's address)
CASES = [
    ("hoard://pygmalion/job/j_12ab", None, "/training/#/trabajos/j_12ab"),
    ("hoard://pygmalion/model/a_77", None, "/training/#/modelos/a_77"),
    ("hoard://pygmalion/artifact/a_78", None, "/training/#/linaje/a_78"),
    ("hoard://pygmalion/dataset-version/dv_1", None, "/training/#/datasets/dv_1"),
    ("hoard://pygmalion/dataset/d_1", None, "/training/#/datasets/d_1"),
    ("hoard://pygmalion/capture/s%201", None, "/training/#/captura/s%201"),
    ("hoard://galton/run/r_9", None, "/evaluation/#/ejecutar/r_9"),
    ("hoard://galton/case/k_3", None, "/evaluation/#/pruebas/k_3?item=case"),
    ("hoard://galton/suite/rapida", None, "/evaluation/#/pruebas/rapida"),
    ("hoard://galton/matrix/m_1", None, "/evaluation/#/arneses/m_1"),
    ("hoard://galton/brief-run/b_1", None, "/evaluation/#/encargos/b_1"),
    ("hoard://galton/web-run/w_1", None, "/evaluation/#/webs/w_1"),
    ("hoard://galton/video-run/v_1", None, "/evaluation/#/videos/v_1"),
    ("hoard://galton/agent-campaign/c_1", None, "/evaluation/#/agentes/c_1"),
    ("hoard://galton/model/m1", None, "/evaluation/#/modelos/m1"),
    ("hoard://galton/rag-set/s_1", None, "/evaluation/#/rag/s_1"),
    ("hoard://galton/rag-run/r_1", None, "/evaluation/#/rag/r_1?item=run"),
    ("hoard://galton/suit-evaluation/e_1", None, "/evaluation/#/trajes/e_1"),
    ("hoard://galton/speech-run/s_1", None, "/evaluation/#/voz/s_1"),
]
# (uri, where it opens instead): the host's home, or the guest's module page on the host
NOT_LINKED = [("hoard://pygmalion/setting/x", "/"), ("hoard://pygmalion/job/a/b", "/"), ("hoard://galton/setting/x", "/evaluation/")]

RESOLVER = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from hoard_link.hub.open_uri import declared_patterns, resolve
data = json.loads(sys.stdin.read())
host, guest = data["host"], data["guest"]
patterns, errors = declared_patterns(host.get("x-family") or {})
apps = [{"id": host["id"], "name": host["name"], "url": "http://app.test", "state": "running", "launchable": True,
         "family": host.get("x-family") or {}},
        {"id": guest["id"], "name": guest["name"], "url": "http://guest.test", "state": "down", "launchable": False,
         "family": guest.get("x-family") or {}}]
print(json.dumps({"patterns": len(patterns), "errors": errors,
                  "results": [resolve(c[0], c[1], apps) for c in data["cases"]]}))
"""


def _manifest(path: Path = ROOT / "faustus-plugin.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _hub_resolve(tmp_path: Path, cases: list) -> dict:
    python = next((HUB / rel for rel in (".venv/Scripts/python.exe", ".venv/bin/python", "venv/Scripts/python.exe",
                                         "venv/bin/python") if (HUB / rel).is_file()), None)
    if python is None or not (HUB / "hoard_link" / "hub" / "open_uri.py").is_file():
        pytest.skip("the Hub repository (with its venv) is not next to this one; set HOARD_HUB_DIR")
    script = tmp_path / "resolve_with_hub.py"
    script.write_text(RESOLVER, encoding="utf-8")
    payload = {"host": _manifest(), "guest": _manifest(GUEST), "cases": cases}
    out = subprocess.run([str(python), str(script), str(HUB)], input=json.dumps(payload), capture_output=True, text=True,
                         timeout=120, cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_open_patterns_are_valid_for_the_hub(tmp_path):
    declared = _manifest()["x-family"]["open"]
    answer = _hub_resolve(tmp_path, [])
    assert answer["errors"] == [] and answer["patterns"] == len(declared) == len(CASES)
    assert _manifest(GUEST)["x-family"]["absorbed_by"]["module"] == "evaluation"      # what the guest's patterns assume


def test_each_uri_opens_the_exact_page(tmp_path):
    answer = _hub_resolve(tmp_path, [[u, loc] for u, loc, _ in CASES] + [[u, None] for u, _ in NOT_LINKED])
    results = answer["results"]
    for (uri, locator, path), res in zip(CASES, results):
        assert res["ok"] and res["exact"] and res["app"] == "pygmalion", (uri, res)
        assert res["url"] == "http://app.test" + path, (uri, locator, res["url"])
    for (uri, path), res in zip(NOT_LINKED, results[len(CASES):]):
        assert res["exact"] is False and res["url"] == "http://app.test" + path, uri


def _pages(client_dir: str) -> tuple[str, dict[str, str]]:
    src = ROOT / client_dir / "src"
    app = (src / "App.jsx").read_text(encoding="utf-8")
    return app, {p.stem: p.read_text(encoding="utf-8") for p in (src / "pages").glob("*.jsx")}


def test_the_routes_exist_in_the_interface():
    for client_dir, base, routes in (
        ("client", "/training/", {"trabajos": "Trabajos", "modelos": "Modelos", "linaje": "Linaje", "datasets": "Datasets",
                                  "captura": "Captura"}),
        ("evaluation-client", "/evaluation/", {"ejecutar": "Ejecutar", "pruebas": "Pruebas", "arneses": "Arneses",
                                               "encargos": "Encargos", "webs": "Webs", "videos": "Videos", "agentes": "Agentes",
                                               "modelos": "Modelos", "rag": "Rag", "trajes": "Trajes", "voz": "Voz"}),
    ):
        app, pages = _pages(client_dir)
        assert "param={route.param}" in app
        for path, page in routes.items():
            assert re.search(rf'path: "{path}", .*component: {page}\b', app), (client_dir, path)
            assert re.search(rf"export default function {page}\(\{{ param\b", pages[page]), (client_dir, page)
        config = "vite.config.js" if client_dir == "client" else "vite.evaluation.config.js"
        assert f"base: '{base}'" in (ROOT / config).read_text(encoding="utf-8")
    declared = {entry["path"].split("#/")[1].split("/")[0] for entry in _manifest()["x-family"]["open"]}
    assert declared == {"trabajos", "modelos", "linaje", "datasets", "captura", "ejecutar", "pruebas", "arneses", "encargos",
                        "webs", "videos", "agentes", "rag", "trajes", "voz"}