"""Inspect the submission form after switching model type to base."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#submissions"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")


def main() -> int:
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
        selects = page.locator("select")
        if selects.count():
            selects.first.select_option("base")
            page.wait_for_timeout(1200)

        fields = page.eval_on_selector_all(
            "input,select,textarea",
            """els => els.map(e => ({
                tag: e.tagName, type: e.type || '', name: e.name || '',
                placeholder: e.placeholder || '', accept: e.accept || '',
                required: !!e.required, value: e.value || '',
                options: e.tagName === 'SELECT' ? [...e.options].map(o => o.value + '|' + o.text) : []
            }))""",
        )
        for field in fields:
            print(field)
        print("--- labels ---")
        for label in page.eval_on_selector_all(
            "label", "els => els.map(e => (e.innerText||'').trim()).filter(Boolean)"
        ):
            print(label)
        page.screenshot(path=str(OUT / "submission-form-base.png"), full_page=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
