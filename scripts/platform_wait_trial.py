"""Wait for the platform trial run by reading its table row."""

from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#runs"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")
TERMINAL = ("完成", "失败", "取消", "结束", "成功", "出错")


def main() -> int:
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP)
        page = browser.contexts[0].pages[0]
        for candidate in browser.contexts[0].pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        last = None
        for _ in range(120):  # up to 30 minutes
            page.wait_for_timeout(15000)
            page.reload(wait_until="domcontentloaded")
            page.wait_for_timeout(2500)
            rows = page.eval_on_selector_all(
                "tr", "els => els.map(e => (e.innerText || '').replace(/\\s+/g, ' ').trim())"
            )
            trial_row = next((row for row in rows if "试运行" in row), "")
            if trial_row != last:
                print(time.strftime("%H:%M:%S"), "row:", trial_row, flush=True)
                last = trial_row
            if any(word in trial_row for word in TERMINAL):
                page.screenshot(path=str(OUT / "trial-terminal.png"), full_page=True)
                print("terminal status reached", flush=True)
                return 0
        print("timeout waiting for terminal status", flush=True)
        return 6


if __name__ == "__main__":
    raise SystemExit(main())
