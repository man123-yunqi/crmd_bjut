#!/usr/bin/env bash
set -euo pipefail

case "${1:-train}" in
  describe|train|predict)
    exec python /app/harness.py "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
