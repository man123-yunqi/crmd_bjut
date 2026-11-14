"""Read-only probe of the competition platform tabs.

Opens each hash route on the existing logged-in tab and dumps its text.
It never clicks submit/upload buttons.

Usage:
    python scripts/platform_probe.py
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
BASE = "https://rsi-index.115.zone/"
OUT = Path(".tmp-tests/platform")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(CDP)
        context = browser.contexts[0]
        page = None
        for candidate in context.pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        if page is None:
            print("platform tab not found")
            return 1

        links = page.eval_on_selector_all(
            "a",
            "els => els.map(e => [(e.innerText||'').trim(), e.getAttribute('href')])",
        )
        print("anchors:")
        seen = set()
        for text, href in links:
            if href and href.startswith("#") and href not in seen:
                seen.add(href)
                print(f"  {href:16s} {text}")

        for href in sorted(seen):
            page.goto(BASE + href, wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(2500)
            text = page.inner_text("body")
            name = href.lstrip("#").replace("/", "_") or "root"
            (OUT / f"{name}.txt").write_text(text, encoding="utf-8")
            print(f"{href}: chars={len(text)} -> {OUT / (name + '.txt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
