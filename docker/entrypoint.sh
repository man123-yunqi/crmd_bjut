#!/usr/bin/env bash
# Container entry point.
#
#   describe/train/predict  官方 SDK 模式（默认 train）
#   run/local-run           旧本地闭环，仅用于开发演示
#   local-predict           旧文件式预测
#   check                   镜像内单元测试
#   shell                   调试 shell
#   <cmd>                   执行指定命令

set -euo pipefail

case "${1:-train}" in
  describe|train|predict)
    exec python /app/harness.py "$@"
    ;;
  run|train-cycle|local-run)
    shift || true
    exec python -m harness.platform_runner "$@"
    ;;
  local-predict|infer|inference)
    shift || true
    exec python -m harness.platform_predict "$@"
    ;;
  check)
    exec python -m unittest discover -s /app/tests
    ;;
  shell)
    exec bash
    ;;
  *)
    exec "$@"
    ;;
esac
