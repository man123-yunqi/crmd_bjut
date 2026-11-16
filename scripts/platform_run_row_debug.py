"""Dump the trial run row HTML to see the exact status fields."""

from __future__ import annotations

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#runs"


def main() -> int:
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP)
        page = browser.contexts[0].pages[0]
        for candidate in browser.contexts[0].pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2500)
        rows = page.eval_on_selector_all(
            "tr",
            """els => els.map(e => ({
                text: (e.innerText||'').replace(/\\s+/g,' ').trim(),
                html: e.outerHTML.slice(0, 1500)
            }))""",
        )
        for row in rows:
            if "试运行" in row["text"]:
                print("TEXT:", row["text"])
                print("HTML:", row["html"])
        cells = page.eval_on_selector_all(
            "td",
            """els => els.map(e => ({
                text: (e.innerText||'').trim(),
                title: e.getAttribute('title')||'',
                cls: e.className||''
            }))""",
        )
        print("CELLS:")
        for cell in cells:
            if cell["text"]:
                print(cell)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
