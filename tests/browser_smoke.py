"""Exercise Folio against a running local backend in fresh browser contexts.

Run from the project root in a second terminal with the default local parser.
    python -m pip install playwright
    python -m playwright install chromium
    python tests/browser_smoke.py --screenshots artifacts/browser

An existing Microsoft Edge installation can replace the Chromium download.
    python tests/browser_smoke.py --channel msedge

Use --port to test another loopback port. Only local-library queries are sent.
The test deletes runs from its newly created sessions before closing them.
"""

import argparse
import json
from pathlib import Path

from playwright.sync_api import Browser, Page, expect, sync_playwright


def capture(page: Page, folder: Path | None, name: str) -> None:
    page.evaluate("() => document.fonts.ready")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), name
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        width = page.viewport_size["width"]
        page.screenshot(path=folder / f"{width}-{name}.png")


def submit(page: Page, query: str) -> None:
    page.locator("#query").fill(query)
    with page.expect_response(
        lambda r: r.url.endswith("/api/runs") and r.request.method == "POST",
        timeout=90_000,
    ) as research:
        page.locator("#query").press("Control+Enter")
    assert research.value.status == 201, research.value.status
    expect(page.locator("h1")).to_have_text(query)


def exercise(page: Page, folder: Path | None) -> None:
    mobile = page.viewport_size["width"] <= 840
    expect(page.locator("#status")).to_have_text("System online")
    capture(page, folder, "workspace")
    page.locator("#source").select_option("live")
    expect(page.locator("#live-note")).to_be_visible()
    page.locator("#source").select_option("local")
    page.locator('[data-action="example"]').first.click()
    question = page.locator("#query").input_value()
    assert "SQuAD" in question
    submit(page, question)
    expect(page.locator(".claim .supported").first).to_be_visible()
    expect(page.locator("#section")).to_contain_text("93.2")
    capture(page, folder, "findings")
    with page.expect_download() as download:
        page.locator('[data-action="download"]').click()
    payload = json.loads(download.value.path().read_text(encoding="utf-8"))
    assert payload["query"] == question and payload["papers"]

    page.locator(".claim .citation").first.click()
    expect(page.locator(".paper").first).to_contain_text("BERT")
    assert page.locator(".paper a").first.get_attribute("href").startswith("https://arxiv.org/pdf/")
    page.locator(".sections a").last.click()
    expect(page.locator(".timeline")).to_contain_text("Verifier")
    capture(page, folder, "log")
    submit(page, "What about SQuAD v2.0?")
    expect(page.locator("a.parent")).to_contain_text(question)
    expect(page.locator("#section")).to_contain_text("83.1")
    page.reload()
    expect(page.locator("a.parent")).to_contain_text(question)
    if mobile:
        page.locator("#toggle").click()
    page.locator('[data-action="search"]').click()
    page.locator("#filter").fill("BERT")
    expect(page.locator("#history a")).to_have_count(1)
    page.locator("#history a").click()
    expect(page.locator("h1")).to_have_text(question)

    if mobile:
        page.locator("#toggle").click()
    page.locator(".new").click()
    expect(page.locator(".home")).to_be_visible()
    submit(page, "Compare ImageNet top-1 accuracy for ResNet and EfficientNet")
    expect(page.locator(".comparison").first).to_contain_text("EfficientNet")
    capture(page, folder, "comparison")
    page.locator(".comparison button").first.click()
    expect(page.locator(".claim:focus")).to_be_visible()

    if mobile:
        page.locator("#toggle").click()
    page.locator(".new").click()
    expect(page.locator(".home")).to_be_visible()
    submit(page, "What ImageNet error did the ResNet ensemble report?")
    page.locator("#filter-pending").check()
    expect(page.locator(".claim").first).to_contain_text("3.57")
    page.locator('[data-action="review"]').first.click()
    note = "Check the ensemble setup before comparing this result with a single model."
    page.locator("#note").fill(note)
    capture(page, folder, "review")
    note += " <strong>Unverified</strong>"
    page.locator("#note").fill(note)
    page.locator('button[value="rejected"]').click()
    expect(page.locator(".rejected").first).to_be_visible()
    page.reload()
    expect(page.locator(".assessment").first).to_contain_text(note)
    expect(page.locator(".assessment strong").filter(has_text="Unverified")).to_have_count(0)
    page.locator('[data-action="delete"]').click()
    page.locator("#delete .primary").click()
    expect(page.locator(".home")).to_be_visible()


def run(browser: Browser, origin: str, folder: Path | None, width: int, height: int) -> None:
    context = browser.new_context(viewport={"width": width, "height": height})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.set_default_timeout(30_000)
    try:
        page.goto(origin)
        exercise(page, folder)
        assert not errors, errors
        print(f"{width} x {height} passed")
    finally:
        # Only clean up this disposable context's runs, including on assertion failures.
        session = page.evaluate("localStorage.getItem('folio.session')")
        if session:
            headers = {"X-Session-ID": session}
            endpoint = f"{origin}/api/runs"
            history = context.request.get(endpoint, headers=headers)
            if history.ok:
                for item in history.json():
                    context.request.delete(f"{endpoint}/{item['id']}", headers=headers)
        context.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--channel", choices=("msedge", "chrome", "chromium"))
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=args.channel, headless=True, args=["--disable-gpu"]
        )
        try:
            for dimensions in [(1440, 920), (390, 844)]:
                run(browser, f"http://127.0.0.1:{args.port}", args.screenshots, *dimensions)
        finally:
            browser.close()
