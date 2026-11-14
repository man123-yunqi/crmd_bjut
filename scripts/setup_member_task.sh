#!/usr/bin/env bash
# One-command bootstrap for a task owner.
#
# Usage (from anywhere in the repo):
#   bash scripts/setup_member_task.sh a-gas
#   bash scripts/setup_member_task.sh b-bearing --packs /path/to/竞赛训练包
#
# What it does:
#   1. switches to the member branch (requires a clean working tree)
#   2. links 竞赛训练包/ if the packs live outside the repo
#   3. copies the official baselines into tasks/<task>/baselines
#   4. initialises the harness state with configs/harness-<x>.member.json
#
# Optional environment:
#   PYTHON=/path/to/python   interpreter to use (default: python3)

set -euo pipefail

TASK="${1:-}"
shift || true
PACKS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --packs)
      PACKS="${2:-}"
      shift 2
      ;;
    *)
      echo "unknown argument: $1"
      exit 2
      ;;
  esac
done

case "$TASK" in
  a-gas)
    PACKAGE="cpu-a-guide-20261110-v1"
    CONFIG="configs/harness-a.member.json"
    BRANCH="feat/a-gas"
    ;;
  b-bearing)
    PACKAGE="cpu-b-rul-20261110-v1"
    CONFIG="configs/harness-b.member.json"
    BRANCH="feat/b-bearing"
    ;;
  c-engine)
    PACKAGE="cpu-c-guide-20261110-v1"
    CONFIG="configs/harness-c.member.json"
    BRANCH="feat/c-engine"
    ;;
  *)
    echo "usage: bash scripts/setup_member_task.sh <a-gas|b-bearing|c-engine> [--packs DIR]"
    exit 2
    ;;
esac

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ ! -d .git ]; then
  echo "[!] not a git repository: $ROOT"
  exit 1
fi

CURRENT="$(git branch --show-current)"
if [ "$CURRENT" != "$BRANCH" ]; then
  if [ -n "$(git status --porcelain)" ]; then
    echo "[!] working tree is dirty. Commit or stash before switching to $BRANCH."
    exit 1
  fi
  echo "[i] switching $CURRENT -> $BRANCH"
  git checkout "$BRANCH"
else
  echo "[i] already on $BRANCH"
fi

if [ -z "$PACKS" ]; then
  PACKS="$ROOT/竞赛训练包"
fi
if [ ! -d "$PACKS/$PACKAGE" ]; then
  echo "[!] training package not found: $PACKS/$PACKAGE"
  echo "    extract the package into the repo root, or pass --packs /path/to/竞赛训练包"
  exit 1
fi
PACKS="$(cd "$PACKS" && pwd)"

if [ ! -e "$ROOT/竞赛训练包" ]; then
  echo "[i] linking $PACKS -> 竞赛训练包"
  ln -s "$PACKS" "$ROOT/竞赛训练包"
elif [ "$(cd "$ROOT/竞赛训练包" && pwd -P)" != "$(cd "$PACKS" && pwd -P)" ] && [ "$PACKS" != "$ROOT/竞赛训练包" ]; then
  echo "[i] 竞赛训练包/ already exists; using it as-is"
fi

if [ ! -d "tasks/$TASK/baselines" ]; then
  echo "[i] copying $PACKAGE/baselines -> tasks/$TASK/baselines"
  cp -r "$PACKS/$PACKAGE/baselines" "tasks/$TASK/baselines"
else
  echo "[i] tasks/$TASK/baselines already exists"
fi

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "[!] python not found: $PY (activate ~/.venvs/aiplus first, or set PYTHON=...)"
  exit 1
fi

echo "[i] initialising harness state with $CONFIG"
"$PY" -m harness.cli init --config "$CONFIG" --force
"$PY" -m harness.cli status --config "$CONFIG" | head -6

cat <<EOF

=== ready ===
task:   $TASK
branch: $BRANCH
code:   tasks/$TASK/baselines
config: $CONFIG

Next:
  1. edit code under tasks/$TASK/
  2. run an experiment:
       $PY -m harness.cli run --config $CONFIG --batch <batch dir> --no-llm
  3. commit only your directory:
       git add tasks/$TASK
       git commit -m "feat($TASK): ..."
       git push origin $BRANCH
EOF
