"""Fetch run details/report from the platform API using the logged-in token."""

from __future__ import annotations

import json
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
        page.wait_for_timeout(3000)

        data = page.evaluate(
            """async () => {
                const session = JSON.parse(sessionStorage.getItem('contest_session'));
                const headers = {Authorization: 'Bearer ' + session.token};
                const runs = await (await fetch('/api/v1/runs', {headers})).json();
                const list = (runs.data && runs.data.list) || [];
                const run = list[0];
                let report = null;
                if (run) {
                    const response = await fetch('/api/v1/runs/' + run.id + '/report', {headers});
                    report = await response.json();
                }
                return {runs, report};
            }"""
        )
        (OUT / "run-api.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        runs = (data.get("runs") or {}).get("data") or {}
        print("runs data keys:", list(runs))
        for run in runs.get("list") or []:
            print(
                "run:",
                run.get("id"),
                run.get("status"),
                run.get("mode"),
                run.get("created_at"),
                "error=", run.get("error"),
                "error_code=", run.get("error_code"),
            )
        report = (data.get("report") or {}).get("data") or {}
        print("report keys:", list(report))
        print("report status:", report.get("status"))
        print("report error:", report.get("error"))
        print("report summary:", str(report.get("summary") or "")[:2000])
        print("full data saved:", OUT / "run-api.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
