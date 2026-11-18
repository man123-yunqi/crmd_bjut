"""仅供离线测试的挂载路径替身；正式镜像使用 contest_submission。"""

import os
import sys
from pathlib import Path

# 本地使用 vendor/template/harness.py 时，避免该脚本文件遮蔽项目 harness 包。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contest_submission

TASKS = contest_submission.TASKS


def train(rnd):
    rnd.parent.root = Path(os.environ["SDK_TEST_PREVIOUS"])
    return contest_submission.train(rnd)


def predict(sample, model_dir):
    return contest_submission.predict(sample, Path(os.environ["SDK_TEST_MODEL"]))
