#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY="${PY:-/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python}"
BATCH_ROOT="${BATCH_ROOT:-output/20260703/batch_random_insert_10}"
OUT="${OUT:-${BATCH_ROOT}_merged}"
IMAGE_TRANSFER_MODE="${IMAGE_TRANSFER_MODE:-auto}"
MERGE_ID="${MERGE_ID:-}"

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
}

require_dir() {
  local path="$1"
  if [[ ! -d "$path" ]]; then
    echo "Missing required directory: $path" >&2
    exit 1
  fi
}

require_file "$PY"
require_dir "$BATCH_ROOT"

echo "Project:  $ROOT_DIR"
echo "Python:   $PY"
echo "Batch:    $BATCH_ROOT"
echo "Output:   $OUT"
echo "Transfer: $IMAGE_TRANSFER_MODE"

cmd=(
  "$PY"
  src/merge_random_insert_batch_datasets.py
  --batch-root "$BATCH_ROOT"
  --out-dir "$OUT"
  --image-transfer-mode "$IMAGE_TRANSFER_MODE"
)

if [[ -n "$MERGE_ID" ]]; then
  cmd+=(--merge-id "$MERGE_ID")
fi

"${cmd[@]}"

echo "Done: $OUT"
