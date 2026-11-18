#!/usr/bin/env bash
# Build and export the Harness submission image.
#
# Usage (WSL, repo root):
#   bash scripts/build_image.sh
#   IMAGE=team/aiplus:submission OUT=dist/harness.tar bash scripts/build_image.sh

set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE="${IMAGE:-aiplus-harness:sdk-v2}"
OUT="${OUT:-dist/harness-sdk-v2.tar}"
PLATFORM="${PLATFORM:-linux/amd64}"

if [ -e "$OUT" ]; then
  printf '[!] 已存在归档，不覆盖：%s；请指定新的 OUT\n' "$OUT" >&2
  exit 1
fi

echo "[i] building $IMAGE for $PLATFORM"
docker build --platform "$PLATFORM" -t "$IMAGE" .

mkdir -p "$(dirname "$OUT")"
echo "[i] exporting to $OUT"
docker save -o "$OUT" "$IMAGE"

SIZE_MB="$(du -m "$OUT" | cut -f1)"
echo "[i] archive: $OUT (${SIZE_MB} MiB)"
if [ "$SIZE_MB" -gt 2048 ]; then
  echo "[!] archive exceeds 2 GiB"
  exit 1
fi
echo "[i] done"
