#!/usr/bin/env bash
# Build the image and run it with the standard /workspace layout.
# Verifies both the closed loop and the independent prediction entry.

set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
IMAGE="${IMAGE:-aiplus-harness:dev}"
PKG="${PKG:-竞赛训练包/cpu-a-guide-20261110-v1}"
OUT="${OUT:-.tmp-tests/container-test}"
TASK="${TASK:-A}"
ACTION="${ACTION:-retrain}"

PKG_ABS="$ROOT/$PKG"
OUT_ABS="$ROOT/$OUT"

if [ ! -d "$PKG_ABS" ]; then
  echo "[!] package not found: $PKG_ABS"
  exit 1
fi

echo "[i] building $IMAGE"
docker build --platform linux/amd64 -t "$IMAGE" .

rm -rf "$OUT_ABS"
mkdir -p "$OUT_ABS/batch" "$OUT_ABS/output" "$OUT_ABS/state"
cp "$PKG_ABS/public/train.jsonl" "$OUT_ABS/batch/train.jsonl"
cp "$PKG_ABS/public/validation.jsonl" "$OUT_ABS/batch/validation.jsonl"
if command -v jq >/dev/null 2>&1; then
  head -n 3 "$OUT_ABS/batch/validation.jsonl" | jq -c '{inputs:.inputs}' > "$OUT_ABS/batch/requests.jsonl"
else
  python3 - "$OUT_ABS/batch/validation.jsonl" "$OUT_ABS/batch/requests.jsonl" <<'PY'
import json, sys
source, target = sys.argv[1], sys.argv[2]
with open(source) as reader, open(target, "w") as writer:
    for _, line in zip(range(3), reader):
        writer.write(json.dumps({"inputs": json.loads(line)["inputs"]}) + "\n")
PY
fi

COMMON=(
  --rm --platform linux/amd64 --cpus=4 -m 8g --network none
  -v "$PKG_ABS:/workspace/package:ro"
  -v "$OUT_ABS/batch:/workspace/batch:ro"
  -v "$OUT_ABS/output:/workspace/output"
  -v "$OUT_ABS/state:/workspace/state"
  -e TASK="$TASK"
)

echo "[i] running one closed-loop cycle (TASK=$TASK, action=$ACTION)"
docker run "${COMMON[@]}" -e FORCE_ACTION="$ACTION" "$IMAGE" run

echo "[i] running prediction"
docker run "${COMMON[@]}" "$IMAGE" local-predict

DECISION="$(python3 -c "import json;print(json.load(open('$OUT_ABS/output/decision.json'))['decision'])")"
echo "[i] decision: $DECISION"
if [ "$DECISION" = "error" ]; then
  echo "[!] closed loop failed; see decision.json"
  exit 1
fi

for file in decision.json validation.json state.json decisions.jsonl checkpoint.npz artifact_manifest.json predictions.jsonl; do
  if [ ! -f "$OUT_ABS/output/$file" ]; then
    echo "[!] missing output: $file"
    exit 1
  fi
done

echo "[i] outputs:"
ls -lh "$OUT_ABS/output"
echo "[i] container test passed"
