"""Capture JSON API responses used by the runs page."""

from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#runs"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")
captured: list[dict] = []


def on_response(response) -> None:
    try:
        content_type = response.headers.get("content-type", "")
        if "json" not in content_type:
            return
        body = response.text()
        captured.append(
            {
                "url": response.url,
                "status": response.status,
                "body": body[:3000],
            }
        )
    except Exception:  # noqa: BLE001
        pass


def main() -> int:
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP)
        page = browser.contexts[0].pages[0]
        for candidate in browser.contexts[0].pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        page.on("response", on_response)
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(6000)
        for item in captured:
            print("URL:", item["url"], "STATUS:", item["status"])
            print(item["body"][:2000])
            print("---")
        (OUT / "api-capture.json").write_text(
            json.dumps(captured, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        storage = page.evaluate(
            """() => ({
                local: Object.keys(localStorage),
                session: Object.keys(sessionStorage)
            })"""
        )
        print("storage keys:", storage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
