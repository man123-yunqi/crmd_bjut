"""Try run detail/log endpoints for the failed trial."""

from __future__ import annotations

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

CDP = "http://127.0.0.1:9223"
URL = "https://rsi-index.115.zone/#runs"
RUN_ID = "5a80bc27f78ace328793f34f1f09ee9c"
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
        page.wait_for_timeout(2000)
        data = page.evaluate(
            """async (runId) => {
                const token = JSON.parse(sessionStorage.getItem('contest_session')).token;
                const headers = {Authorization: 'Bearer ' + token};
                const paths = [
                    '/api/v1/runs/' + runId,
                    '/api/v1/runs/' + runId + '/report',
                    '/api/v1/runs/' + runId + '/logs',
                    '/api/v1/runs/' + runId + '/console',
                    '/api/v1/runs/' + runId + '/events',
                    '/api/v1/runs/' + runId + '/detail',
                    '/api/v1/runs/' + runId + '/artifacts'
                ];
                const results = {};
                for (const path of paths) {
                    try {
                        const response = await fetch(path, {headers});
                        const text = await response.text();
                        results[path] = {status: response.status, body: text.slice(0, 8000)};
                    } catch (error) {
                        results[path] = {status: 0, body: String(error)};
                    }
                }
                return results;
            }""",
            RUN_ID,
        )
        (OUT / "run-detail-api.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for path, item in data.items():
            print(path, "status:", item["status"])
            print(item["body"][:1200])
            print("---")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
