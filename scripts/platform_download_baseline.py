"""Download the first platform baseline package (read-only action)."""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#baselines"
OUT = Path(".tmp-tests/platform/baselines")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(CDP)
        context = browser.contexts[0]
        page = None
        for candidate in context.pages:
            if "rsi-index.115.zone" in candidate.url:
                page = candidate
                break
        if page is None:
            print("platform tab not found")
            return 1
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(6000)

        buttons = page.locator("button:has-text('下载训练包')")
        count = buttons.count()
        print("download buttons:", count)
        if count == 0:
            print(page.inner_text("body")[:800])
            return 1
        for index in range(count):
            name = ["A", "B", "C"][index] if index < 3 else str(index)
            with page.expect_download(timeout=120000) as download_info:
                page.evaluate(
                    """(index) => {
                        const buttons = [...document.querySelectorAll('button')]
                            .filter(b => b.innerText.includes('下载训练包'));
                        buttons[index].click();
                    }""",
                    index,
                )
            download = download_info.value
            target = OUT / f"{name}-{download.suggested_filename}"
            download.save_as(str(target))
            print(f"{name}: {target} ({target.stat().st_size / 1024 / 1024:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
