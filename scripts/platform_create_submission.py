"""Fill the submission-version form, optionally saving it.

Usage:
    python scripts/platform_create_submission.py --dry-run
    python scripts/platform_create_submission.py --save
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#submissions"
ROOT = Path(r"E:\competition\人工智能+")
OUT = ROOT / ".tmp-tests" / "platform"
DOCUMENT = ROOT / "dist" / "智训引擎—从容面队—yunqi" / "01_方法说明" / "方法说明.md"
TRAINING_URL = "https://swanlab.cn/@crmd_bjut/industrial-self-evolution"
SOURCE_URL = "https://github.com/man123-yunqi/crmd_bjut"
MODEL = "Qwen/Qwen3.8-27B"


def api_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("PYTRIO_API_KEY="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value:
                return value
    raise SystemExit("PYTRIO_API_KEY not found in .env")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.save and not args.dry_run:
        print("choose --dry-run or --save")
        return 2
    if not DOCUMENT.is_file():
        print("document not found:", DOCUMENT)
        return 2
    key = api_key()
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
        page.wait_for_timeout(2500)
        if "退出工作台" not in page.inner_text("body"):
            print("NOT LOGGED IN")
            return 3
        for label in ("关闭", "不再显示"):
            try:
                page.locator(f"button:has-text('{label}')").last.click(timeout=800)
            except Exception:  # noqa: BLE001
                pass

        page.evaluate(
            """() => {
                const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('用于新版本'));
                if (b) b.click();
            }"""
        )
        page.wait_for_timeout(600)
        page.evaluate(
            """() => {
                const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('新建提交版本'));
                if (b) b.click();
            }"""
        )
        page.wait_for_timeout(2000)

        page.locator("select").first.select_option("base")
        page.wait_for_timeout(800)
        page.locator("select[name=model]").select_option(MODEL)
        page.locator("input[name=training_url]").fill(TRAINING_URL)
        page.locator("input[name=source_url]").fill(SOURCE_URL)
        page.locator("input[name=api_key]").fill(key)
        page.locator("input[type=file]").last.set_input_files(str(DOCUMENT))
        page.wait_for_timeout(800)

        selected = page.locator("input[placeholder='请先在镜像列表选择已就绪镜像']").input_value()
        print("model:", MODEL)
        print("training_url:", TRAINING_URL)
        print("source_url:", SOURCE_URL)
        print("api_key loaded:", len(key), "chars")
        print("document:", DOCUMENT.name, f"{DOCUMENT.stat().st_size} bytes")
        print("image archive id:", selected)
        page.screenshot(path=str(OUT / "submission-filled.png"), full_page=True)

        if args.dry_run:
            print("dry run: form filled, not saved")
            return 0

        clicked = page.evaluate(
            """() => {
                const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('核对并保存新版本'));
                if (!b) return false;
                b.click();
                return true;
            }"""
        )
        print("save clicked:", clicked)
        page.wait_for_timeout(4000)
        page.screenshot(path=str(OUT / "submission-saved.png"), full_page=True)
        body = page.inner_text("body")
        print("--- page excerpt ---")
        print(body[-1800:])
        print("--- buttons ---")
        for text in page.eval_on_selector_all(
            "button", "els => els.map(e => (e.innerText||'').trim()).filter(Boolean)"
        ):
            print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
