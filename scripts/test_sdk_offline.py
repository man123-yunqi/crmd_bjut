#!/usr/bin/env python3
"""只运行官方 SDK 离线回归；显式排除可能计费的 test_live。"""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = """
import os, sys, unittest
os.environ.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
sys.path.insert(0, sys.argv[1])
suite = unittest.defaultTestLoader.loadTestsFromNames([
    "tests.test_sdk", "tests.test_contract_regressions", "tests.test_transport_regressions"
])
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(not result.wasSuccessful())
"""

if __name__ == "__main__":
    raise SystemExit(subprocess.call(
        [sys.executable, "-I", "-X", "utf8", "-c", CODE,
         str(ROOT / "vendor" / "contest-harness-sdk-1.0.2")], cwd=ROOT,
    ))
