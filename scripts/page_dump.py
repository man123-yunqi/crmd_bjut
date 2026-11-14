"""Open a URL in the automation Edge and dump its title/text.

Usage:
    python scripts/page_dump.py https://github.com/owner/repo
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
OUT = Path(".tmp-tests")


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: page_dump.py <url>")
        return 2
    url = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(CDP)
        context = browser.contexts[0]
        page = context.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(3000)
        title = page.title()
        text = page.inner_text("body")
        (OUT / "page-dump.txt").write_text(text, encoding="utf-8")
        try:
            page.screenshot(path=str(OUT / "page-dump.png"), full_page=False)
        except Exception as exc:  # noqa: BLE001
            print("screenshot failed:", exc)
        print("TITLE:", title)
        print("URL:", page.url)
        print(text[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
