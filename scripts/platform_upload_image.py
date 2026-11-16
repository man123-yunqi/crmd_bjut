"""Upload the harness image archive to the competition platform.

This performs a real write action: it uploads dist/harness.tar and clicks the
upload button. It does not create a submission version or start a trial run.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#submissions"
IMAGE = Path(r"E:\competition\人工智能+\dist\harness.tar")
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")


def main() -> int:
    if not IMAGE.is_file():
        print("image archive not found:", IMAGE)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP)
        context = browser.contexts[0]
        page = None
        for candidate in context.pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        if page is None:
            page = context.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(3000)
        text = page.inner_text("body")
        if "退出工作台" not in text:
            print("NOT LOGGED IN: please log in to the platform first")
            return 3

        # Close the announcement dialog if it is covering the page.
        for label in ("关闭", "不再显示"):
            try:
                page.locator(f"button:has-text('{label}')").last.click(timeout=1500)
                page.wait_for_timeout(500)
            except Exception:  # noqa: BLE001
                pass

        # Playwright refuses >50 MB transfers over CDP; DOM.setFileInputFiles
        # makes the local browser read the file directly.
        cdp = page.context.new_cdp_session(page)
        cdp.send("DOM.enable")
        document = cdp.send("DOM.getDocument")
        node = cdp.send(
            "DOM.querySelector",
            {"nodeId": document["root"]["nodeId"], "selector": "input[name=archive]"},
        )
        if not node.get("nodeId"):
            print("file input not found")
            return 4
        cdp.send("DOM.setFileInputFiles", {"files": [str(IMAGE)], "nodeId": node["nodeId"]})
        page.wait_for_timeout(1000)
        clicked = page.evaluate(
            """() => {
                const button = [...document.querySelectorAll('button')]
                    .find(b => b.innerText.includes('上传镜像'));
                if (!button) return false;
                button.click();
                return true;
            }"""
        )
        if not clicked:
            print("upload button not found")
            return 4
        print("upload started:", IMAGE.name, f"{IMAGE.stat().st_size / 1024 / 1024:.1f} MiB")

        last = ""
        for index in range(72):
            page.wait_for_timeout(5000)
            body = page.inner_text("body")
            lines = [line.strip() for line in body.splitlines() if line.strip()]
            interesting = [
                line for line in lines
                if any(word in line for word in ("上传", "处理", "导入", "可用", "镜像", "失败", "核验"))
            ]
            current = " | ".join(interesting[-6:])
            if current != last:
                print(f"[{index * 5:03d}s] {current}")
                last = current
            if "镜像可用" in body:
                print("IMAGE READY")
                page.screenshot(path=str(OUT / "upload-ready.png"), full_page=True)
                return 0
            if "无效" in body or "失败" in body:
                page.screenshot(path=str(OUT / "upload-failed.png"), full_page=True)
                print("UPLOAD MAY HAVE FAILED")
                return 5
        page.screenshot(path=str(OUT / "upload-timeout.png"), full_page=True)
        print("timed out waiting for ready; check the page manually")
        return 6


if __name__ == "__main__":
    sys.exit(main())
