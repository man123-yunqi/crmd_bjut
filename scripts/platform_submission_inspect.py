"""Open the submission-version form and dump its fields without saving."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#submissions"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")


def main() -> int:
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

        for label in ("关闭", "不再显示"):
            try:
                page.locator(f"button:has-text('{label}')").last.click(timeout=1000)
            except Exception:  # noqa: BLE001
                pass

        selected = page.evaluate(
            """() => {
                const button = [...document.querySelectorAll('button')]
                    .find(b => b.innerText.includes('用于新版本'));
                if (!button) return false;
                button.click();
                return true;
            }"""
        )
        print("selected image:", selected)
        page.wait_for_timeout(1000)

        opened = page.evaluate(
            """() => {
                const button = [...document.querySelectorAll('button')]
                    .find(b => b.innerText.includes('新建提交版本'));
                if (!button) return false;
                button.click();
                return true;
            }"""
        )
        print("opened form:", opened)
        page.wait_for_timeout(2500)

        html = page.content()
        (OUT / "submission-form.html").write_text(html, encoding="utf-8")
        try:
            page.screenshot(path=str(OUT / "submission-form.png"), full_page=True)
        except Exception as exc:  # noqa: BLE001
            print("screenshot failed:", exc)

        fields = page.eval_on_selector_all(
            "input,select,textarea",
            """els => els.map(e => ({
                tag: e.tagName,
                type: e.type || '',
                name: e.name || '',
                placeholder: e.placeholder || '',
                accept: e.accept || '',
                required: !!e.required,
                options: e.tagName === 'SELECT'
                    ? [...e.options].map(o => o.value + '|' + o.text)
                    : []
            }))""",
        )
        print("fields:")
        for field in fields:
            print(" ", field)

        print("buttons:")
        for text in page.eval_on_selector_all(
            "button", "els => els.map(e => (e.innerText||'').trim()).filter(Boolean)"
        ):
            print(" ", text)

        body = page.inner_text("body")
        print("body excerpt:")
        print(body[-1500:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
