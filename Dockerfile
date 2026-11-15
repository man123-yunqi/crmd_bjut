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
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN pip install --no-cache-dir \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    numpy==1.26.4

COPY harness ./harness
COPY configs ./configs
COPY tasks ./tasks
COPY tests ./tests
COPY docker ./docker
COPY docs/container-contract.md ./CONTAINER.md
COPY README.md requirements.txt ./

RUN chmod +x docker/entrypoint.sh \
    && printf '#!/bin/sh\nexec /app/docker/entrypoint.sh run "$@"\n' > /app/run.sh \
    && printf '#!/bin/sh\nexec /app/docker/entrypoint.sh predict "$@"\n' > /app/predict.sh \
    && chmod +x /app/run.sh /app/predict.sh \
    && mkdir -p /workspace/package /workspace/batch /workspace/state /workspace/output

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["run"]
