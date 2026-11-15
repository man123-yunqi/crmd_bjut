#!/usr/bin/env bash
# Container entry point.
#
#   run    (default) run one harness cycle on /workspace/batch
#   check            run the unit tests inside the image
#   shell            interactive shell for debugging
#   <cmd>            execute any command

set -euo pipefail

case "${1:-run}" in
  run|train|train-cycle)
    shift || true
    exec python -m harness.platform_runner "$@"
    ;;
  predict|infer|inference)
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
