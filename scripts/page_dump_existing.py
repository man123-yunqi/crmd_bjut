"""Dump an existing tab (keeps its sessionStorage login state).

Usage:
    python scripts/page_dump_existing.py rsi-index.115.zone
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
OUT = Path(".tmp-tests")


def main() -> int:
    needle = sys.argv[1] if len(sys.argv) > 1 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(CDP)
        context = browser.contexts[0]
        candidates = []
        for index, page in enumerate(context.pages):
            if needle and needle not in page.url:
                continue
            try:
                text = page.inner_text("body")
            except Exception as exc:  # noqa: BLE001
                print(f"page {index}: read failed {exc}")
                continue
            candidates.append((index, page, text))
            print(f"page {index}: chars={len(text)} url={page.url}")
        if not candidates:
            print("no matching page found")
            return 1
        # Prefer the tab that is not showing the login form.
        candidates.sort(key=lambda item: ("登录工作台" in item[2], -len(item[2])))
        index, page, text = candidates[0]
        (OUT / "existing-page.txt").write_text(text, encoding="utf-8")
        try:
            page.screenshot(path=str(OUT / "existing-page.png"), full_page=True)
        except Exception as exc:  # noqa: BLE001
            print("screenshot failed:", exc)
        print(f"selected page {index}, chars={len(text)}, url={page.url}")
        print(text[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
