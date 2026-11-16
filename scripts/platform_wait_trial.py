"""Wait for the platform trial run to finish and print status changes."""

from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#runs"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")
STATUSES = ("准备中", "排队中", "运行中", "完成", "成功", "失败", "已取消", "已结束")
TERMINAL = {"完成", "成功", "失败", "已取消", "已结束"}


def status_of(text: str) -> str:
    for status in STATUSES:
        if status in text:
            return status
    return "unknown"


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
        for _ in range(80):  # up to 20 minutes
            page.wait_for_timeout(15000)
            page.reload(wait_until="domcontentloaded")
            page.wait_for_timeout(2500)
            text = page.inner_text("body")
            status = status_of(text)
            if status != last:
                print(time.strftime("%H:%M:%S"), "status:", status, flush=True)
                last = status
            if status in TERMINAL:
                page.screenshot(path=str(OUT / "trial-terminal.png"), full_page=True)
                lines = [
                    line.strip() for line in text.splitlines()
                    if any(word in line for word in (
                        "试运行", "状态", "完成", "失败", "取消", "报告", "训练", "评测", "已用", "剩余"
                    ))
                ]
                print("\n".join(lines[-25:]), flush=True)
                return 0
        print("timeout waiting for terminal status", flush=True)
        return 6


if __name__ == "__main__":
    raise SystemExit(main())
