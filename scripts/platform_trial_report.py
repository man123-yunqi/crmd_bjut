"""Open the trial run report and dump its contents."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#runs"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")


def main() -> int:
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP)
        page = browser.contexts[0].pages[0]
        for candidate in browser.contexts[0].pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(3000)
        clicked = page.evaluate(
            """() => {
                const el = [...document.querySelectorAll('button,a')]
                    .find(x => x.innerText.includes('查看训练与评测报告'));
                if (!el) return false;
                el.click();
                return true;
            }"""
        )
        print("report clicked:", clicked)
        page.wait_for_timeout(5000)
        text = page.inner_text("body")
        (OUT / "trial-report.txt").write_text(text, encoding="utf-8")
        page.screenshot(path=str(OUT / "trial-report.png"), full_page=True)
        print("--- report excerpt ---")
        print(text[-4000:])
        print("--- buttons ---")
        for label in page.eval_on_selector_all(
            "button", "els => els.map(e => (e.innerText||'').trim()).filter(Boolean)"
        ):
            print(label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
