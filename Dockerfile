FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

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

COPY vendor/contest-harness-sdk-1.0.2/pyproject.toml vendor/contest-harness-sdk-1.0.2/README.md /opt/contest-harness-sdk/
COPY vendor/contest-harness-sdk-1.0.2/contest_harness /opt/contest-harness-sdk/contest_harness
RUN pip install --no-cache-dir --no-deps \
    -i https://pypi.tuna.tsinghua.edu.cn/simple /opt/contest-harness-sdk
COPY vendor/contest-harness-sdk-1.0.2/template/harness.py /app/harness.py
COPY contest_submission.py /app/contest_submission.py
COPY harness ./harness
COPY configs ./configs
COPY tasks ./tasks
COPY --chmod=0755 docker/entrypoint.sh ./docker/entrypoint.sh
RUN mkdir -p /workspace

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["train"]
