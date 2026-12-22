"""Exercise the family boundary without reading any installed data."""
import socket
import threading
import time

import pytest
import uvicorn

from fusion_tests.test_fusion import app, client, switch  # noqa: F401
from pygmalion_hoard.fusion.app import create_app
from pygmalion_hoard.fusion.family import fam_open, fam_related


def test_family_scripts_and_disabled_modules(client, app, monkeypatch):
    def unexpected(**kwargs):
        pytest.fail("A disabled module must not query memory")

    monkeypatch.setattr(fam_related, "related", unexpected)
    for name in ("related", "uri-links"):
        response = client.get(f"/api/family/{name}.js")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/javascript")
    response = client.get("/api/family/related", params={"uri": "hoard://galton/suite/rapida"})
    assert response.json()["reason"] == "declined"
    assert all(module.app is None for module in app.state.modules.values())
    assert client.post("/api/family/open", json={"uri": "javascript:alert(1)"}).status_code == 400


def test_the_shell_serves_the_things_of_the_training_side_and_a_file_sent_here_opens_it(client, app, tmp_path):
    headers = {"Authorization": "Bearer " + app.state.token}
    assert client.get("/api/family/things").status_code == 409                       # nothing is started by looking
    table = tmp_path / "tarjetas.csv"
    table.write_text("pregunta,respuesta\n" + "".join(f"p{i},r{i}\n" for i in range(5)), encoding="utf-8")
    made = client.post("/api/agent/call", json={"name": "dataset_from_file", "arguments": {"path": str(table)}}, headers=headers)
    assert made.status_code == 200, made.text
    uri = f"hoard://pygmalion/dataset/{made.json()['dataset']['id']}"
    assert [t["uri"] for t in client.get("/api/family/things").json()["things"]] == [uri]
    assert client.get("/api/family/things/preview", params={"uri": uri}).json()["blocks"][0]["total"] == 5
    assert client.get("/api/family/material", params={"uri": uri, "type": "table/csv", "raw": 1}).text.startswith("prompt,response")
    assert client.get("/api/family/gestures.js").status_code == 200


def test_related_reads_only_the_stored_title_and_declines_private_items(client, app, monkeypatch):
    calls = []

    def memory(**kwargs):
        calls.append(kwargs)
        return {"ok": True, "items": []}

    monkeypatch.setattr(fam_related, "related", memory)
    switch(client, "training")
    switch(client, "evaluation")
    training = app.state.modules["training"].app.state.services.store
    evaluation = app.state.modules["evaluation"].app.state.services.store
    dataset = training.create_dataset("Synthetic private dataset", "text", "Internal note")
    model = training.create_artifact("base", "example/generic-model",
                                     recipe={"repo_id": "example/generic-model"}, notes="Internal note")
    custom = evaluation.create_suite(name="Private suite", description="Internal note", category="custom")
    for uri in (f"hoard://pygmalion/dataset/{dataset['id']}", f"hoard://galton/suite/{custom['id']}",
                "hoard://galton/suite/certainly-absent", "hoard://pygmalion/model/fake%2Ffolder"):
        assert client.get("/api/family/related", params={"uri": uri}).json()["reason"] == "declined"
    assert calls == []

    uri = f"hoard://pygmalion/model/{model['id']}"
    response = client.get("/api/family/related", params={
        "uri": uri, "title": "Override", "text": "Internal note", "scope": "world", "limit": 50,
    })
    assert response.json() == {"ok": True, "items": []}
    assert response.headers["cache-control"] == "no-store"
    assert calls == [{"uri": uri, "title": "example/generic-model", "exclude_app": ("pygmalion", "galton"),
                      "limit": 6, "timeout_s": 4.0}]


@pytest.fixture
def live_family(tmp_path, monkeypatch):
    for name in ("PYGMALION_OFFLINE", "GALTON_OFFLINE", "GALTON_FAKE"):
        monkeypatch.setenv(name, "1")
    for name in ("PYGMALION_SCHEDULER", "GALTON_SCHEDULER", "HOARD_HUB_AUTOSTART"):
        monkeypatch.setenv(name, "0")

    with socket.socket() as listener:
        listener.bind(("localhost", 0))
        port = listener.getsockname()[1]
        app = create_app(data_dir=tmp_path / "synthetic", port=port)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 30
            while thread.is_alive() and not server.started and time.monotonic() < deadline:
                thread.join(0.05)
            assert server.started
            yield app, f"http://localhost:{port}"
        finally:
            server.should_exit = True
            thread.join(30)
            assert not thread.is_alive()


def test_family_details_and_links_headless(live_family, monkeypatch):
    pw_api = pytest.importorskip("playwright.sync_api")
    app, base = live_family
    memory_calls = []
    opened = []

    def memory(**kwargs):
        memory_calls.append(kwargs)
        return {"ok": True, "items": [], "apps": []}

    def resolve(uri, locator=None, **kwargs):
        return {"ok": True, "url": base + "/evaluation/#/pruebas/rapida", "app": "pygmalion",
                "app_name": "Example Studio", "exact": True, "action": "start"}

    def open_item(uri, locator=None, **kwargs):
        opened.append((uri, kwargs["start"]))
        return {"ok": True, "opened": True}

    monkeypatch.setattr(fam_related, "related", memory)
    monkeypatch.setattr(fam_open, "open_target", resolve)
    monkeypatch.setattr(fam_open, "open_in_app", open_item)
    with pw_api.sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        try:
            setup = browser.new_context()
            for module in ("training", "evaluation"):
                assert setup.request.put(base + f"/api/modules/{module}", data={"enabled": True}).ok
            setup.close()
            store = app.state.modules["training"].app.state.services.store
            dataset = store.create_dataset(
                "Synthetic record", "text", "See hoard://galton/suite/rapida and <b>literal markup</b>.",
            )
            for width in (1440, 390):
                for lang in ("es", "en"):
                    context = browser.new_context(
                        viewport={"width": width, "height": 900}, reduced_motion="reduce",
                        service_workers="block",
                    )
                    try:
                        context.add_init_script(
                            f"localStorage.setItem('pygmalion-lang', '{lang}');"
                            f"localStorage.setItem('galton-lang', '{lang}');"
                        )
                        page = context.new_page()
                        errors = []
                        page.on("pageerror", lambda error: errors.append(str(error)))
                        page.goto(base + f"/training/#/datasets/{dataset['id']}", wait_until="domcontentloaded")
                        heading = page.get_by_role("heading", name="Synthetic record", exact=False)
                        pw_api.expect(heading).to_be_focused()
                        pw_api.expect(heading).to_have_attribute("data-hoard-arrived", "")
                        pw_api.expect(page.locator("html")).to_have_attribute("lang", lang)
                        assert page.get_by_text("<b>literal markup</b>", exact=False).is_visible()
                        link = page.locator("hoard-links a")
                        pw_api.expect(link).to_have_count(1)
                        if (width, lang) == (1440, "en"):
                            link.press("Enter")
                            dialog = page.get_by_role("alertdialog")
                            pw_api.expect(dialog).to_be_visible()
                            assert not opened
                            dialog.get_by_role("button", name="Start and open", exact=True).click()
                            pw_api.expect(dialog).to_have_count(0)
                            assert opened == [("hoard://galton/suite/rapida", True)]

                        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                        assert not memory_calls or all(call["uri"].startswith("hoard://galton/suite/") for call in memory_calls)
                        page.goto(base + "/evaluation/#/pruebas/rapida", wait_until="domcontentloaded")
                        pw_api.expect(page.locator("h1[data-hoard-arrived]")).to_be_focused()
                        empty = "Nada relacionado en otras aplicaciones" if lang == "es" else "Nothing related in other apps"
                        pw_api.expect(page.get_by_text(empty, exact=True)).to_be_visible()
                        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                        assert not errors, errors
                    finally:
                        context.close()
        finally:
            browser.close()
