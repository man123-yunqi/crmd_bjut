"""Finalize the base-model submission and show the resulting version status."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")


def main() -> int:
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP)
        page = browser.contexts[0].pages[0]
        for candidate in browser.contexts[0].pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        clicked = page.evaluate(
            """() => {
                const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('确认使用基础模型并提交'));
                if (!b) return false;
                b.click();
                return true;
            }"""
        )
        print("final confirm clicked:", clicked)
        page.wait_for_timeout(6000)
        page.screenshot(path=str(OUT / "submission-final.png"), full_page=True)
        body = page.inner_text("body")
        print("--- page excerpt ---")
        print(body[-2500:])
        print("--- buttons ---")
        for text in page.eval_on_selector_all(
            "button", "els => els.map(e => (e.innerText||'').trim()).filter(Boolean)"
        ):
            print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
