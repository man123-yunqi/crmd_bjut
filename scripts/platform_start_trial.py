"""Start one trial run and show the confirmation/status text.

This consumes one of the 10 team-wide trial runs.
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#submissions"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")


def body_snippet(page) -> str:
    text = page.inner_text("body")
    lines = [
        line.strip() for line in text.splitlines()
        if any(word in line for word in ("试运行", "确认", "开始", "配额", "评测", "已用", "剩余"))
    ]
    return " | ".join(lines[-10:])


def main() -> int:
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP)
        page = browser.contexts[0].pages[0]
        for candidate in browser.contexts[0].pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(3000)

        clicked = page.evaluate(
            """() => {
                const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('试运行训练与评测'));
                if (!b) return false;
                b.click();
                return true;
            }"""
        )
        print("trial button clicked:", clicked)
        page.wait_for_timeout(2500)
        print("after click:", body_snippet(page))
        page.screenshot(path=str(OUT / "trial-confirm.png"), full_page=True)
        for text in page.eval_on_selector_all(
            "button", "els => els.map(e => (e.innerText||'').trim()).filter(Boolean)"
        ):
            print("button:", text)

        for label in ("确认试运行", "开始试运行", "确认", "确定"):
            result = page.evaluate(
                """(label) => {
                    const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes(label));
                    if (!b) return false;
                    b.click();
                    return true;
                }""",
                label,
            )
            if result:
                print("confirm clicked:", label)
                page.wait_for_timeout(4000)
                break
        else:
            print("no confirm button found; check page manually")

        print("status:", body_snippet(page))
        page.screenshot(path=str(OUT / "trial-started.png"), full_page=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
