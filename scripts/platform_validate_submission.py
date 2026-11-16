"""Run the platform's submission validation (does not start a trial run)."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
OUT = Path(r"E:\competition\人工智能+\.tmp-tests\platform")


def main() -> int:
    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP)
        page = browser.contexts[0].pages[0]
        for candidate in browser.contexts[0].pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        clicked = page.evaluate(
            """() => {
                const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('校验提交'));
                if (!b) return false;
                b.click();
                return true;
            }"""
        )
        print("validate clicked:", clicked)
        last = ""
        for index in range(36):
            page.wait_for_timeout(5000)
            body = page.inner_text("body")
            lines = [
                line.strip() for line in body.splitlines()
                if any(word in line for word in ("校验", "审核", "通过", "失败", "模型", "额度", "协议", "草稿"))
            ]
            current = " | ".join(lines[-10:])
            if current != last:
                print(f"[{index * 5:03d}s] {current}")
                last = current
            if "校验通过" in body or "验证通过" in body:
                print("VALIDATION PASSED")
                page.screenshot(path=str(OUT / "submission-validated.png"), full_page=True)
                return 0
            if "校验失败" in body or "验证失败" in body:
                page.screenshot(path=str(OUT / "submission-validation-failed.png"), full_page=True)
                print("VALIDATION FAILED")
                return 5
        page.screenshot(path=str(OUT / "submission-validation-timeout.png"), full_page=True)
        print("validation still pending; check manually")
        return 6


if __name__ == "__main__":
    raise SystemExit(main())
