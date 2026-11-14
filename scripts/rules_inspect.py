"""Open the first ruleset on the repository rules page and dump its details."""

from __future__ import annotations

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://github.com/man123-yunqi/crmd_bjut/settings/rules"


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(CDP)
        page = browser.contexts[0].new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2500)
        links = page.eval_on_selector_all(
            "a",
            "els => els.map(e => [ (e.innerText||'').trim(), e.href ])"
            ".filter(x => x[1].includes('/settings/rules/'))",
        )
        print("ruleset links:", links)
        if not links:
            print(page.inner_text("body")[:1500])
            return 1
        target = links[0][1]
        page.goto(target, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2500)
        text = page.inner_text("body")
        print("URL:", page.url)
        print(text[:2500])
        with open(".tmp-tests/ruleset.txt", "w", encoding="utf-8") as stream:
            stream.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
