"""Show the current trial/run status from the platform runs page."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#runs"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")


def main() -> int:
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP)
        page = browser.contexts[0].pages[0]
        for candidate in browser.contexts[0].pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(4000)
        text = page.inner_text("body")
        lines = [
            line.strip() for line in text.splitlines()
            if any(word in line for word in (
                "试运行", "正式", "运行", "状态", "队列", "训练", "评测", "报告", "失败", "完成", "已用", "剩余"
            ))
        ]
        print("url:", page.url)
        print("\n".join(lines[-30:]))
        page.screenshot(path=str(OUT / "trial-status.png"), full_page=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
