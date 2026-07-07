#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY="${PY:-/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python}"
MANIFEST="${MANIFEST:-output/asset_manifest_13_665F_gs0p5x.json}"
DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/../00_dataset/vehicle_asset_replay/nuscenes_f050}"
GS_PARA_DIR="${GS_PARA_DIR:-$DATASET_ROOT/gs_para}"
SOURCE_ROOT="${SOURCE_ROOT:-$DATASET_ROOT}"
SAM_MASK_ROOT="${SAM_MASK_ROOT:-output/sam_vehicle_mask_tracks_f050}"
RUN_TIMESTAMP="${RUN_TIMESTAMP:-$(date '+%Y%m%d_%H%M%S')}"
BATCH_ROOT="${BATCH_ROOT:-output/${RUN_TIMESTAMP}_v005_batch50}"
BATCH_SIZE="${BATCH_SIZE:-50}"
BASE_SEED="${BASE_SEED:-2026070600}"
MAX_TOTAL_ATTEMPTS="${MAX_TOTAL_ATTEMPTS:-$((BATCH_SIZE * 4))}"
FPS="${FPS:-6.0}"
NUM_INSERTIONS="${NUM_INSERTIONS:-}"
MIN_INSERTIONS="${MIN_INSERTIONS:-2}"
MAX_INSERTIONS="${MAX_INSERTIONS:-8}"
MIN_SUCCESSFUL_INSERTIONS="${MIN_SUCCESSFUL_INSERTIONS:-2}"
PLACEMENT_POLICY="${PLACEMENT_POLICY:-random_top_k}"
PLACEMENT_ATTEMPTS="${PLACEMENT_ATTEMPTS:-96}"
TOP_K="${TOP_K:-100}"
MIN_INSERT_CLEARANCE="${MIN_INSERT_CLEARANCE:-2.0}"
MAX_INSERT_BBOX_IOU="${MAX_INSERT_BBOX_IOU:-0.35}"
FRONT_OCCLUSION_MODE="${FRONT_OCCLUSION_MODE:-ignore}"
FINAL_IMAGE_SUBDIR="${FINAL_IMAGE_SUBDIR:-frames/original_with_inserted_asset_sam_occluded}"
RENDER_FRAME_EXPORT_PROFILE="${RENDER_FRAME_EXPORT_PROFILE:-composite_with_asset_layers}"
RENDER_WRITE_VIDEOS="${RENDER_WRITE_VIDEOS:-0}"
KEEP_RENDER="${KEEP_RENDER:-1}"
BUILD_SAM_MASKS="${BUILD_SAM_MASKS:-0}"
BUILD_SKIP_PREVIEW_ASSETS="${BUILD_SKIP_PREVIEW_ASSETS:-1}"
BUILD_SKIP_RENDER_SUMMARIES="${BUILD_SKIP_RENDER_SUMMARIES:-0}"
BUILD_SKIP_README="${BUILD_SKIP_README:-1}"
PRUNE_DATASET_EXTRAS="${PRUNE_DATASET_EXTRAS:-0}"
ASSET_COLOR_BRIGHTNESS="${ASSET_COLOR_BRIGHTNESS:-1.0}"
ASSET_COLOR_EXPOSURE="${ASSET_COLOR_EXPOSURE:-0.0}"
ASSET_COLOR_CONTRAST="${ASSET_COLOR_CONTRAST:-1.0}"
ASSET_COLOR_SATURATION="${ASSET_COLOR_SATURATION:-1.0}"
ASSET_COLOR_GAMMA="${ASSET_COLOR_GAMMA:-1.0}"
ASSET_COLOR_RGB_MULTIPLIER="${ASSET_COLOR_RGB_MULTIPLIER:-1.0 1.0 1.0}"
ASSET_COLOR_TUNING_CONFIG="${ASSET_COLOR_TUNING_CONFIG:-}"
SINGLE_RUN_SCRIPT="$ROOT_DIR/scripts/run_random_insert_v005_rgb_sam_occlusion.sh"

CAMERAS=(
  CAM_FRONT
  CAM_FRONT_LEFT
  CAM_FRONT_RIGHT
  CAM_BACK_LEFT
  CAM_BACK_RIGHT
  CAM_BACK
)

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
}

require_non_negative_int() {
  local name="$1"
  local value="$2"
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    echo "$name must be a non-negative integer, got: $value" >&2
    exit 1
  fi
}

require_positive_int() {
  local name="$1"
  local value="$2"
  require_non_negative_int "$name" "$value"
  if (( value <= 0 )); then
    echo "$name must be greater than 0, got: $value" >&2
    exit 1
  fi
}

determine_num_insertions() {
  local sample_seed="$1"
  if [[ -n "$NUM_INSERTIONS" ]]; then
    printf '%s\n' "$NUM_INSERTIONS"
    return 0
  fi
  "$PY" - "$sample_seed" "$MIN_INSERTIONS" "$MAX_INSERTIONS" <<'PY'
import random
import sys

seed = int(sys.argv[1])
min_insertions = int(sys.argv[2])
max_insertions = int(sys.argv[3])
print(random.Random(seed).randint(min_insertions, max_insertions))
PY
}

write_batch_config() {
  local output_path="$1"
  "$PY" - "$output_path" <<'PY'
import json
import os
import sys
from datetime import datetime

keys = [
    "RUN_TIMESTAMP",
    "BATCH_ROOT",
    "BATCH_SIZE",
    "BASE_SEED",
    "MAX_TOTAL_ATTEMPTS",
    "MANIFEST",
    "DATASET_ROOT",
    "GS_PARA_DIR",
    "SOURCE_ROOT",
    "SAM_MASK_ROOT",
    "NUM_INSERTIONS",
    "MIN_INSERTIONS",
    "MAX_INSERTIONS",
    "MIN_SUCCESSFUL_INSERTIONS",
    "PLACEMENT_POLICY",
    "PLACEMENT_ATTEMPTS",
    "TOP_K",
    "MIN_INSERT_CLEARANCE",
    "MAX_INSERT_BBOX_IOU",
    "FRONT_OCCLUSION_MODE",
    "FINAL_IMAGE_SUBDIR",
    "RENDER_FRAME_EXPORT_PROFILE",
    "RENDER_WRITE_VIDEOS",
    "KEEP_RENDER",
    "BUILD_SAM_MASKS",
    "BUILD_SKIP_PREVIEW_ASSETS",
    "BUILD_SKIP_RENDER_SUMMARIES",
    "BUILD_SKIP_README",
    "PRUNE_DATASET_EXTRAS",
    "ASSET_COLOR_BRIGHTNESS",
    "ASSET_COLOR_EXPOSURE",
    "ASSET_COLOR_CONTRAST",
    "ASSET_COLOR_SATURATION",
    "ASSET_COLOR_GAMMA",
    "ASSET_COLOR_RGB_MULTIPLIER",
    "ASSET_COLOR_TUNING_CONFIG",
]
data = {key.lower(): os.environ.get(key, "") for key in keys}
data["created_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2, ensure_ascii=False)
PY
}

require_file "$PY"
require_file "$MANIFEST"
require_file "$SINGLE_RUN_SCRIPT"
require_positive_int "BATCH_SIZE" "$BATCH_SIZE"
require_non_negative_int "BASE_SEED" "$BASE_SEED"
require_positive_int "MAX_TOTAL_ATTEMPTS" "$MAX_TOTAL_ATTEMPTS"
if (( MAX_TOTAL_ATTEMPTS < BATCH_SIZE )); then
  echo "MAX_TOTAL_ATTEMPTS must be >= BATCH_SIZE" >&2
  exit 1
fi
if [[ -n "$NUM_INSERTIONS" ]]; then
  require_positive_int "NUM_INSERTIONS" "$NUM_INSERTIONS"
  INSERTION_MODE="fixed"
else
  require_positive_int "MIN_INSERTIONS" "$MIN_INSERTIONS"
  require_positive_int "MAX_INSERTIONS" "$MAX_INSERTIONS"
  if (( MAX_INSERTIONS < MIN_INSERTIONS )); then
    echo "MAX_INSERTIONS must be >= MIN_INSERTIONS" >&2
    exit 1
  fi
  INSERTION_MODE="random_range"
fi

for cam in "${CAMERAS[@]}"; do
  require_file "$SAM_MASK_ROOT/$cam/index.json"
done

mkdir -p "$BATCH_ROOT/logs"
rm -f "$BATCH_ROOT/batch_failures.jsonl" "$BATCH_ROOT/batch_summary.json"
export RUN_TIMESTAMP BATCH_ROOT BATCH_SIZE BASE_SEED MAX_TOTAL_ATTEMPTS
export MANIFEST DATASET_ROOT GS_PARA_DIR SOURCE_ROOT SAM_MASK_ROOT
export NUM_INSERTIONS MIN_INSERTIONS MAX_INSERTIONS MIN_SUCCESSFUL_INSERTIONS
export PLACEMENT_POLICY PLACEMENT_ATTEMPTS TOP_K MIN_INSERT_CLEARANCE MAX_INSERT_BBOX_IOU FRONT_OCCLUSION_MODE
export FINAL_IMAGE_SUBDIR RENDER_FRAME_EXPORT_PROFILE RENDER_WRITE_VIDEOS KEEP_RENDER BUILD_SAM_MASKS
export BUILD_SKIP_PREVIEW_ASSETS BUILD_SKIP_RENDER_SUMMARIES BUILD_SKIP_README PRUNE_DATASET_EXTRAS
export ASSET_COLOR_BRIGHTNESS ASSET_COLOR_EXPOSURE ASSET_COLOR_CONTRAST ASSET_COLOR_SATURATION ASSET_COLOR_GAMMA ASSET_COLOR_RGB_MULTIPLIER ASSET_COLOR_TUNING_CONFIG
write_batch_config "$BATCH_ROOT/batch_config.json"

echo "Project:       $ROOT_DIR"
echo "Python:        $PY"
echo "Manifest:      $MANIFEST"
echo "Dataset:       $DATASET_ROOT"
echo "gs_para:       $GS_PARA_DIR"
echo "Batch root:    $BATCH_ROOT"
echo "Batch size:    $BATCH_SIZE"
echo "Base seed:     $BASE_SEED"
echo "Max attempts:  $MAX_TOTAL_ATTEMPTS"
echo "SAM masks:     $SAM_MASK_ROOT"
echo "Build masks:   $BUILD_SAM_MASKS"
if [[ "$INSERTION_MODE" == "fixed" ]]; then
  echo "Insertions:    $NUM_INSERTIONS (fixed)"
else
  echo "Insertions:    random in [$MIN_INSERTIONS, $MAX_INSERTIONS]"
fi
echo "Min success:   $MIN_SUCCESSFUL_INSERTIONS"
echo "Policy:        $PLACEMENT_POLICY"
echo "Attempts:      $PLACEMENT_ATTEMPTS"
echo "Top K:         $TOP_K"
echo "Final image:   $FINAL_IMAGE_SUBDIR"
echo "Frame export:  $RENDER_FRAME_EXPORT_PROFILE"
echo "Keep render:   $KEEP_RENDER"
echo "Asset color:   brightness=$ASSET_COLOR_BRIGHTNESS exposure=$ASSET_COLOR_EXPOSURE contrast=$ASSET_COLOR_CONTRAST saturation=$ASSET_COLOR_SATURATION gamma=$ASSET_COLOR_GAMMA rgb=($ASSET_COLOR_RGB_MULTIPLIER)"
echo "Palette tune:  ${ASSET_COLOR_TUNING_CONFIG:-none}"

success_count=0
attempt_index=0
while (( success_count < BATCH_SIZE && attempt_index < MAX_TOTAL_ATTEMPTS )); do
  sample_name="$(printf 'sample_%03d' "$success_count")"
  sample_root="$BATCH_ROOT/$sample_name"
  sample_seed=$((BASE_SEED + attempt_index))
  sample_num_insertions="$(determine_num_insertions "$sample_seed")"
  sample_render="$sample_root/render"
  sample_out="$sample_root/dataset"
  sample_log="$BATCH_ROOT/logs/${sample_name}_seed_${sample_seed}.log"

  echo "[$(date '+%F %T')] run $sample_name attempt=$attempt_index seed=$sample_seed requested_insertions=$sample_num_insertions"
  rm -rf "$sample_root"
  mkdir -p "$sample_root"

  if PY="$PY" \
    RUN_TIMESTAMP="${sample_name}_seed_${sample_seed}" \
    RUN_ROOT="$sample_root" \
    MANIFEST="$MANIFEST" \
    DATASET_ROOT="$DATASET_ROOT" \
    GS_PARA_DIR="$GS_PARA_DIR" \
    SOURCE_ROOT="$SOURCE_ROOT" \
    SAM_MASK_ROOT="$SAM_MASK_ROOT" \
    RENDER="$sample_render" \
    OUT="$sample_out" \
    SEED="$sample_seed" \
    FPS="$FPS" \
    NUM_INSERTIONS="$sample_num_insertions" \
    MIN_SUCCESSFUL_INSERTIONS="$MIN_SUCCESSFUL_INSERTIONS" \
    PLACEMENT_POLICY="$PLACEMENT_POLICY" \
    PLACEMENT_ATTEMPTS="$PLACEMENT_ATTEMPTS" \
    TOP_K="$TOP_K" \
    MIN_INSERT_CLEARANCE="$MIN_INSERT_CLEARANCE" \
    MAX_INSERT_BBOX_IOU="$MAX_INSERT_BBOX_IOU" \
    FRONT_OCCLUSION_MODE="$FRONT_OCCLUSION_MODE" \
    BUILD_SAM_MASKS="$BUILD_SAM_MASKS" \
    BUILD_SKIP_PREVIEW_ASSETS="$BUILD_SKIP_PREVIEW_ASSETS" \
    BUILD_SKIP_RENDER_SUMMARIES="$BUILD_SKIP_RENDER_SUMMARIES" \
    BUILD_SKIP_README="$BUILD_SKIP_README" \
    FINAL_IMAGE_SUBDIR="$FINAL_IMAGE_SUBDIR" \
    RENDER_FRAME_EXPORT_PROFILE="$RENDER_FRAME_EXPORT_PROFILE" \
    RENDER_WRITE_VIDEOS="$RENDER_WRITE_VIDEOS" \
    KEEP_RENDER="$KEEP_RENDER" \
    ASSET_COLOR_BRIGHTNESS="$ASSET_COLOR_BRIGHTNESS" \
    ASSET_COLOR_EXPOSURE="$ASSET_COLOR_EXPOSURE" \
    ASSET_COLOR_CONTRAST="$ASSET_COLOR_CONTRAST" \
    ASSET_COLOR_SATURATION="$ASSET_COLOR_SATURATION" \
    ASSET_COLOR_GAMMA="$ASSET_COLOR_GAMMA" \
    ASSET_COLOR_RGB_MULTIPLIER="$ASSET_COLOR_RGB_MULTIPLIER" \
    ASSET_COLOR_TUNING_CONFIG="$ASSET_COLOR_TUNING_CONFIG" \
    "$SINGLE_RUN_SCRIPT" >"$sample_log" 2>&1; then
    "$PY" - "$sample_out" "$sample_seed" "$sample_num_insertions" "$sample_root/run_config.json" <<'PY'
import json
import sys
from pathlib import Path

dataset_dir = Path(sys.argv[1])
seed = int(sys.argv[2])
requested = int(sys.argv[3])
output_path = Path(sys.argv[4])
summary = json.loads((dataset_dir / "generation_summary.json").read_text(encoding="utf-8"))
sample_count = int(summary.get("sample_count") or 0)
sample_data_count = int(summary.get("sample_data_count") or 0)
synthetic_count = int(summary.get("synthetic_annotation_count") or 0)
if sample_count <= 0 or sample_data_count <= 0 or synthetic_count <= 0:
    raise SystemExit(
        f"Invalid generated sample: sample_count={sample_count}, "
        f"sample_data_count={sample_data_count}, synthetic_annotation_count={synthetic_count}"
    )
data = {
    "seed": seed,
    "requested_insertions": requested,
    "asset_ids": summary.get("asset_ids", []),
    "num_insertions": summary.get("num_insertions"),
    "sample_count": sample_count,
    "sample_data_count": sample_data_count,
    "sample_annotation_count": len(
        json.loads((dataset_dir / "v1.0-trainval" / "sample_annotation.json").read_text(encoding="utf-8"))
    ),
    "synthetic_annotation_count": synthetic_count,
    "dataset_dir": str(dataset_dir),
}
output_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
PY
    echo "[$(date '+%F %T')] success $sample_name seed=$sample_seed"
    success_count=$((success_count + 1))
  else
    status=$?
    echo "[$(date '+%F %T')] failed $sample_name seed=$sample_seed status=$status; see $sample_log"
    "$PY" - "$BATCH_ROOT/batch_failures.jsonl" "$sample_name" "$sample_seed" "$status" "$sample_log" <<'PY'
import json
import sys
from datetime import datetime

path, sample_name, seed, status, log_path = sys.argv[1:]
record = {
    "time": datetime.now().astimezone().isoformat(timespec="seconds"),
    "sample_name": sample_name,
    "seed": int(seed),
    "status": int(status),
    "log_path": log_path,
}
with open(path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
PY
    rm -rf "$sample_root"
  fi

  attempt_index=$((attempt_index + 1))
done

if (( success_count < BATCH_SIZE )); then
  echo "Only generated $success_count/$BATCH_SIZE successful samples after $attempt_index attempts." >&2
  exit 1
fi

echo "[$(date '+%F %T')] build batch summary"
summary_cmd=(
  "$PY"
  src/build_random_insert_batch_summary.py
  --batch-root "$BATCH_ROOT"
  --batch-size "$BATCH_SIZE"
  --manifest "$MANIFEST"
  --insertion-mode "$INSERTION_MODE"
)
if [[ "$INSERTION_MODE" == "fixed" ]]; then
  summary_cmd+=(--num-insertions "$NUM_INSERTIONS")
else
  summary_cmd+=(--min-insertions "$MIN_INSERTIONS" --max-insertions "$MAX_INSERTIONS")
fi
"${summary_cmd[@]}"

if [[ "$PRUNE_DATASET_EXTRAS" == "1" ]]; then
  echo "[$(date '+%F %T')] prune dataset extras"
  for dataset_dir in "$BATCH_ROOT"/sample_*/dataset; do
    rm -rf "$dataset_dir/preview" "$dataset_dir/render_summaries"
    rm -f "$dataset_dir/README.md"
  done
fi

echo "Done: $BATCH_ROOT"
