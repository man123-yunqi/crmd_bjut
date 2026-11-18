# Harness submission image for the 智训引擎 evaluation platform.
#
# Build (linux/amd64 is required by the platform):
#   docker build --platform linux/amd64 -t aiplus-harness:dev .
# Export:
#   docker save -o harness.tar aiplus-harness:dev
#
# The image contains code only: no datasets, checkpoints or model weights.
# The platform mounts the baseline package and batch data at runtime.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BASELINE_CPU_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN pip install --no-cache-dir \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    numpy==1.26.4

# 已核对摘要的官方 SDK；不需要 Node、pi 或容器内的外部模型客户端。
COPY vendor/contest-harness-sdk-1.0.2/pyproject.toml vendor/contest-harness-sdk-1.0.2/README.md /opt/contest-harness-sdk/
COPY vendor/contest-harness-sdk-1.0.2/contest_harness /opt/contest-harness-sdk/contest_harness
RUN pip install --no-cache-dir --no-deps \
    -i https://pypi.tuna.tsinghua.edu.cn/simple /opt/contest-harness-sdk
COPY vendor/contest-harness-sdk-1.0.2/template/harness.py /app/harness.py
COPY contest_submission.py /app/contest_submission.py

COPY harness ./harness
COPY configs ./configs
COPY tasks ./tasks
# 正式镜像只带核心/SDK 回归；开发机付费搜索脚本及其测试不进入镜像。
COPY tests/test_harness.py tests/test_sdk_bridge.py tests/sdk_fixture_submission.py ./tests/
COPY scripts/sdk_smoke.py ./scripts/sdk_smoke.py
COPY docker ./docker
COPY docs/container-contract.md ./CONTAINER.md
COPY README.md requirements.txt ./

RUN chmod +x docker/entrypoint.sh \
    && printf '#!/bin/sh\nexec /app/docker/entrypoint.sh train "$@"\n' > /app/run.sh \
    && printf '#!/bin/sh\nexec /app/docker/entrypoint.sh predict "$@"\n' > /app/predict.sh \
    && chmod +x /app/run.sh /app/predict.sh \
    && mkdir -p /workspace/package /workspace/batch /workspace/state /workspace/output

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["train"]
