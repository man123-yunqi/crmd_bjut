"""Dump the PyTRiO dashboard from an already-running Edge (CDP).

Prereqs:
  1. Edge started with --remote-debugging-port=9223 and a dedicated profile
     (see scripts/launch_edge_debug.ps1).
  2. The user has logged in inside that window.

Usage:
  .venv\\Scripts\\python.exe scripts\\pytrio_dump.py

Outputs (gitignored):
  .tmp-tests\\pytrio-dashboard.txt
  .tmp-tests\\pytrio-dashboard.png
  .tmp-tests\\pytrio-links.txt

Note: API keys are masked before anything is written to disk.
"""

import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
ROOT = Path(r"E:\competiton\人工智能+")
OUT_DIR = ROOT / ".tmp-tests"


def redact(text: str) -> str:
    text = re.sub(
        r"(?i)((?:api[_-]?key|access[_-]?key|secret|token|password)\s*[:：=]\s*)(\S+)",
        r"\1***REDACTED***",
        text,
    )
    text = re.sub(r"\bsk-[A-Za-z0-9_\-]{6,}\b", "sk-***REDACTED***", text)
    return text


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(CDP)
        contexts = browser.contexts
        if not contexts:
            print("No browser context found.")
            return 1
        ctx = contexts[0]

        page = None
        for pg in ctx.pages:
            if "pytrio.com" in pg.url:
                page = pg
                break
        if page is None and ctx.pages:
            page = ctx.pages[0]
            page.goto("https://pytrio.com/dashboard", wait_until="domcontentloaded", timeout=60000)
        if page is None:
            page = ctx.new_page()
            page.goto("https://pytrio.com/dashboard", wait_until="domcontentloaded", timeout=60000)

        page.wait_for_timeout(3000)
        try:
            text = page.inner_text("body")
        except Exception as exc:  # noqa: BLE001
            print(f"inner_text failed: {exc}")
            text = ""

        links = page.eval_on_selector_all(
            "a",
            "els => els.map(e => (e.innerText || '').trim() + '\\t' + e.href)",
        )

        (OUT_DIR / "pytrio-dashboard.txt").write_text(redact(text), encoding="utf-8")
        (OUT_DIR / "pytrio-links.txt").write_text("\n".join(links), encoding="utf-8")
        try:
            page.screenshot(path=str(OUT_DIR / "pytrio-dashboard.png"), full_page=True)
        except Exception as exc:  # noqa: BLE001
            print(f"screenshot failed: {exc}")

        print("URL:", page.url)
        print("chars:", len(text))
        print("links:", len(links))
        print("saved:", OUT_DIR / "pytrio-dashboard.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
