from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SCREENSHOT = ROOT / "docs/screenshots/asa-demo-home.png"


def main() -> int:
    SCREENSHOT.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
        console_errors: list[str] = []
        page.on("pageerror", lambda error: console_errors.append(str(error)))
        page.goto("http://127.0.0.1:7860", wait_until="domcontentloaded", timeout=120_000)
        page.wait_for_load_state("networkidle", timeout=90_000)
        page.get_by_text("Pronunciation evidence, made inspectable.").wait_for(timeout=30_000)
        page.get_by_text("Research prototype", exact=False).wait_for()
        page.screenshot(path=str(SCREENSHOT), full_page=True)
        page.get_by_role("tab", name="Configured example").click()
        page.get_by_role("button", name="Load configured example").click()
        page.wait_for_timeout(3000)
        body_text = page.locator("body").inner_text()
        if "No permission-cleared example is configured" not in body_text:
            raise AssertionError("Configured example mode did not show its missing-bundle message")
        print("Example mode shows the expected missing-bundle message.")
        page.screenshot(path=str(ROOT / "docs/screenshots/asa-demo-example-state.png"), full_page=True)
        if console_errors:
            raise AssertionError("Browser page errors: " + " | ".join(console_errors))
        browser.close()
    print(f"Browser smoke passed; screenshot: {SCREENSHOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
