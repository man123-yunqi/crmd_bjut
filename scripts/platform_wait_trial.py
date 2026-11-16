"""Wait for the trial run, reconnecting/relaunching Edge if needed."""

from __future__ import annotations

import socket
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#runs"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")
TERMINAL = ("完成", "失败", "取消", "结束", "成功", "出错")
LAUNCH = (
    'Start-Process "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe" '
    '-ArgumentList "--remote-debugging-port=9223",'
    '"--user-data-dir=E:\\competition\\人工智能+\\.browser-profile",'
    '"--no-first-run","--no-default-browser-check","https://rsi-index.115.zone/#runs"'
)


def cdp_alive() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 9223), timeout=2):
            return True
    except OSError:
        return False


def ensure_browser() -> None:
    if cdp_alive():
        return
    print(time.strftime("%H:%M:%S"), "relaunching Edge", flush=True)
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", LAUNCH], check=False)
    for _ in range(20):
        time.sleep(1)
        if cdp_alive():
            return


def read_row() -> str:
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP, timeout=10000)
        context = browser.contexts[0]
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(2500)
        rows = page.eval_on_selector_all(
            "tr", "els => els.map(e => (e.innerText || '').replace(/\\s+/g, ' ').trim())"
        )
        return next((row for row in rows if "试运行" in row), "")


def main() -> int:
    last = None
    for _ in range(120):  # up to 60 minutes at 30s
        ensure_browser()
        try:
            trial_row = read_row()
        except Exception as exc:  # noqa: BLE001
            print(time.strftime("%H:%M:%S"), "read failed:", type(exc).__name__, flush=True)
            time.sleep(15)
            continue
        if trial_row != last:
            print(time.strftime("%H:%M:%S"), "row:", trial_row, flush=True)
            last = trial_row
        if any(word in trial_row for word in TERMINAL):
            print("terminal status reached", flush=True)
            return 0
        time.sleep(30)
    print("timeout waiting for terminal status", flush=True)
    return 6


if __name__ == "__main__":
    raise SystemExit(main())
