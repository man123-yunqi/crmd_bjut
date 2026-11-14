"""Upload a small, reproducible run to verify the shared SwanLab cloud."""

from __future__ import annotations

import math
import os
import random
from datetime import datetime, timezone

import swanlab


def main() -> None:
    seed = 42
    random.seed(seed)
    member = os.getenv("TEAM_MEMBER", "unnamed")
    project = os.getenv("TEAM_PROJECT", "industrial-self-evolution")
    workspace = os.getenv("TEAM_WORKSPACE", "crmd_bjut")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    run_options = {
        "project": project,
        "name": f"p00_smoke_{member}_{stamp}",
        "description": "Cloud connectivity smoke test; no model training.",
        "tags": ["p00", "smoke-test", member],
        "config": {
            "stage": "smoke",
            "seed": seed,
            "source": "scripts/swanlab_smoke.py",
        },
    }
    if workspace:
        run_options["workspace"] = workspace

    swanlab.init(
        **run_options,
    )

    for step in range(1, 6):
        loss = 1.0 / (step + 1) + random.uniform(-0.01, 0.01)
        swanlab.log(
            {
                "train/loss": loss,
                "compute/gpu_hours_cumulative": 0.0,
                "compute/wall_clock_seconds": step * 0.1,
            },
            step=step,
        )
        print(f"step={step} loss={math.fsum([loss]):.6f}")

    swanlab.finish()
    print("Smoke test finished. Check the shared project in the SwanLab cloud.")


if __name__ == "__main__":
    main()

