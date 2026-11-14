"""Read-only DOM inspection of the platform submission page.

Lists buttons, links, inputs and keyword contexts. It does not click anything.
"""

from __future__ import annotations

import re
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
BASE = "https://rsi-index.115.zone/"
OUT = Path(".tmp-tests/platform")

KEYWORDS = [
    "entrypoint", "ENTRYPOINT", "cmd", "CMD", "env", "ENV", "PYTRIO",
    "SwanLab", "input", "output", "batch", "健康", "health", "启动",
    "命令", "挂载", "volume", "/data", "/workspace", "SDK", "接口",
]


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

        page.goto(BASE + "#submissions", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(3000)

        print("== buttons ==")
        for text in page.eval_on_selector_all(
            "button", "els => els.map(e => (e.innerText||'').trim()).filter(Boolean)"
        ):
            print("  ", text)

        print("== links ==")
        for text, href in page.eval_on_selector_all(
            "a", "els => els.map(e => [(e.innerText||'').trim(), e.getAttribute('href')])"
        ):
            if text or href:
                print(f"   {text!r} -> {href}")

        print("== inputs ==")
        for item in page.eval_on_selector_all(
            "input,textarea",
            "els => els.map(e => [e.tagName, e.type||'', e.placeholder||'', e.name||''])",
        ):
            print("  ", item)

        html = page.content()
        (OUT / "submissions.html").write_text(html, encoding="utf-8")
        print(f"== keyword contexts (html {len(html)} chars) ==")
        lowered = html.lower()
        for word in KEYWORDS:
            for match in re.finditer(re.escape(word.lower()), lowered):
                start = max(0, match.start() - 80)
                snippet = re.sub(r"\s+", " ", html[start:match.start() + 120])
                print(f"  [{word}] ...{snippet}...")
                break
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
