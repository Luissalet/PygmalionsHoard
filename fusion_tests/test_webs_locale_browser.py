"""The running evaluation module localizes the built-in Website cards and shell link."""
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from pygmalion_hoard.fusion.app import create_app

ROOT = Path(__file__).resolve().parents[1]


def test_webs_locales(tmp_path, monkeypatch):
    playwright = pytest.importorskip("playwright.sync_api")
    if not (ROOT / "galton_hoard/static/index.html").is_file():
        pytest.skip("Build the evaluation client with npm run build")
    monkeypatch.setenv("PYGMALION_SCHEDULER", "0")
    monkeypatch.setenv("GALTON_SCHEDULER", "0")
    monkeypatch.setenv("HOARD_HUB_AUTOSTART", "0")

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(data_dir=tmp_path / "data", port=port), log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 30
            while thread.is_alive() and not server.started and time.monotonic() < deadline:
                time.sleep(0.05)
            assert server.started, "Pygmalion did not start"

            base = f"http://127.0.0.1:{port}"
            with playwright.sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome", headless=True)
                try:
                    setup = browser.new_page()
                    setup.goto(base)
                    switch = setup.locator("#evaluation [role=switch]")
                    playwright.expect(switch).not_to_be_checked()
                    switch.click()
                    playwright.expect(switch).to_be_checked()
                    playwright.expect(setup.locator("#summary")).to_contain_text("1 ")       # on in the server, not only in the switch
                    setup.close()

                    for width, height in ((1280, 800), (390, 844)):
                        for locale, heading, home, cards in (
                            ("es", "Webs", "Funciones", (
                                ("Ficha de producto", "Una página de producto con cabecera, foto, precio y un botón que suma a la cesta.", "fácil"),
                                ("Página de precios", "Tres planes con un selector mensual o anual que cambia los precios.", "fácil"),
                                ("Lista de tareas", "Añadir tareas, marcarlas como hechas y filtrar entre todas, pendientes y hechas.", "media"),
                                ("Blog de dos páginas", "Un índice de notas con enlaces a cada artículo y una página de artículo con vuelta al índice.", "media"),
                            )),
                            ("en", "Websites", "Functions", (
                                ("Product page", "A product page with a header, a photo, a price and a button that adds the product to the basket.", "easy"),
                                ("Pricing page", "Three plans with a monthly or yearly switch that changes the prices.", "easy"),
                                ("To-do list", "Add tasks, mark them as done and filter by all, pending or done.", "medium"),
                                ("Two-page blog", "An index with links to each article and an article page with a link back to the index.", "medium"),
                            )),
                        ):
                            page = browser.new_page(viewport={"width": width, "height": height})
                            page.add_init_script(f"localStorage.setItem('galton-lang', '{locale}')")
                            errors = []
                            page.on("pageerror", lambda error: errors.append(str(error)))
                            page.goto(base + "/evaluation/#/webs", wait_until="domcontentloaded")
                            playwright.expect(page.get_by_role("heading", name=heading, exact=True)).to_be_visible()
                            link = page.get_by_role("link", name=home, exact=True)
                            playwright.expect(link).to_be_visible()
                            playwright.expect(link).to_have_attribute("href", "/")
                            if width == 1280:
                                module_name = "Evaluation" if locale == "en" else "Evaluación"
                                playwright.expect(page.locator(".shell-bar").get_by_text(module_name, exact=True)).to_be_visible()
                            rows = page.locator("label.panel:has(input[type=checkbox])")
                            playwright.expect(rows).to_have_count(4)
                            for index, (title, description, level) in enumerate(cards):
                                row = rows.nth(index)
                                playwright.expect(row.get_by_text(title, exact=True)).to_be_visible()
                                playwright.expect(row.get_by_text(description, exact=True)).to_be_visible()
                                playwright.expect(row.get_by_text(level, exact=True)).to_be_visible()
                            page.screenshot(path=str(tmp_path / f"webs-{width}-{locale}.png"), full_page=True)
                            if locale == "en":
                                page.get_by_role("button", name="Español", exact=True).click()
                                playwright.expect(page.get_by_role("link", name="Funciones", exact=True)).to_be_visible()
                                playwright.expect(rows.nth(0).get_by_text("Ficha de producto", exact=True)).to_be_visible()
                            assert not errors, errors
                            page.close()
                finally:
                    browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            assert not thread.is_alive(), "Pygmalion did not stop"
