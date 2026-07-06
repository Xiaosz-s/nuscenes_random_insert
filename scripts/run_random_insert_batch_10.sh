#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY="${PY:-/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python}"
MANIFEST="${MANIFEST:-output/asset_manifest_13_665F_gs0p5x.json}"
DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/../00_dataset/vehicle_asset_replay/nuscenes_f050}"
GS_PARA_DIR="${GS_PARA_DIR:-$DATASET_ROOT/gs_para}"
SCENE_PLY="${SCENE_PLY:-$DATASET_ROOT/nusences_generalization/scene_full_f050.ply}"
SOURCE_ROOT="${SOURCE_ROOT:-$DATASET_ROOT}"
BATCH_SIZE="${BATCH_SIZE:-10}"
BASE_SEED="${BASE_SEED:-42}"
BATCH_ROOT="${BATCH_ROOT:-output/samples}"
FPS="${FPS:-6.0}"
NUM_INSERTIONS="${NUM_INSERTIONS:-}"
MIN_INSERTIONS="${MIN_INSERTIONS:-2}"
MAX_INSERTIONS="${MAX_INSERTIONS:-8}"
MIN_SUCCESSFUL_INSERTIONS="${MIN_SUCCESSFUL_INSERTIONS:-2}"
PLACEMENT_POLICY="${PLACEMENT_POLICY:-random_top_k}"
PLACEMENT_ATTEMPTS="${PLACEMENT_ATTEMPTS:-64}"
TOP_K="${TOP_K:-80}"
MIN_INSERT_CLEARANCE="${MIN_INSERT_CLEARANCE:-2.0}"
MAX_INSERT_BBOX_IOU="${MAX_INSERT_BBOX_IOU:-0.35}"
FRONT_OCCLUSION_MODE="${FRONT_OCCLUSION_MODE:-ignore}"
PRUNE_DATASET_EXTRAS="${PRUNE_DATASET_EXTRAS:-1}"
KEEP_RENDER="${KEEP_RENDER:-0}"
BUILD_SKIP_PREVIEW_ASSETS="${BUILD_SKIP_PREVIEW_ASSETS:-1}"
BUILD_SKIP_RENDER_SUMMARIES="${BUILD_SKIP_RENDER_SUMMARIES:-1}"
BUILD_SKIP_README="${BUILD_SKIP_README:-1}"
FINAL_IMAGE_SUBDIR="${FINAL_IMAGE_SUBDIR:-frames/insert_render}"
APPLY_SCENE_AFFINE="${APPLY_SCENE_AFFINE:-0}"
RENDER_FRAME_EXPORT_PROFILE="${RENDER_FRAME_EXPORT_PROFILE:-auto}"
INSERT_RENDER_MODE="${INSERT_RENDER_MODE:-joint_scene_render}"
RENDER_WRITE_VIDEOS="${RENDER_WRITE_VIDEOS:-0}"
SINGLE_RUN_SCRIPT="$ROOT_DIR/scripts/run_random_insert_v004_all_assets_random_grounded.sh"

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

require_file "$PY"
require_file "$MANIFEST"
require_file "$SINGLE_RUN_SCRIPT"
require_positive_int "BATCH_SIZE" "$BATCH_SIZE"
require_non_negative_int "BASE_SEED" "$BASE_SEED"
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

mkdir -p "$BATCH_ROOT"
rm -f "$BATCH_ROOT/batch_summary.json"

echo "Project:      $ROOT_DIR"
echo "Python:       $PY"
echo "Manifest:     $MANIFEST"
echo "Dataset:      $DATASET_ROOT"
echo "gs_para:      $GS_PARA_DIR"
echo "Batch root:   $BATCH_ROOT"
echo "Batch size:   $BATCH_SIZE"
echo "Base seed:    $BASE_SEED"
if [[ "$INSERTION_MODE" == "fixed" ]]; then
  echo "Insertions:   $NUM_INSERTIONS (fixed)"
else
  echo "Insertions:   random in [$MIN_INSERTIONS, $MAX_INSERTIONS]"
fi
echo "Policy:       $PLACEMENT_POLICY"
echo "Min success:  $MIN_SUCCESSFUL_INSERTIONS"
echo "Attempts:     $PLACEMENT_ATTEMPTS"
echo "Front occ:    $FRONT_OCCLUSION_MODE"
echo "Final image:  $FINAL_IMAGE_SUBDIR"
echo "Frame export: $RENDER_FRAME_EXPORT_PROFILE"
echo "Insert mode:  $INSERT_RENDER_MODE"
echo "Scene affine: $APPLY_SCENE_AFFINE"
echo "Write videos: $RENDER_WRITE_VIDEOS"
echo "Prune extra:  $PRUNE_DATASET_EXTRAS"
echo "Keep render:  $KEEP_RENDER"

for ((i = 0; i < BATCH_SIZE; i++)); do
  sample_name="$(printf 'sample_%03d' "$i")"
  sample_root="$BATCH_ROOT/$sample_name"
  sample_seed=$((BASE_SEED + i))
  sample_num_insertions="$(determine_num_insertions "$sample_seed")"
  sample_render="$sample_root/render"
  sample_out="$sample_root/dataset"

  echo "[$(date '+%F %T')] run $sample_name with seed=$sample_seed num_insertions=$sample_num_insertions"
  PY="$PY" \
  MANIFEST="$MANIFEST" \
  DATASET_ROOT="$DATASET_ROOT" \
  GS_PARA_DIR="$GS_PARA_DIR" \
  SCENE_PLY="$SCENE_PLY" \
  SOURCE_ROOT="$SOURCE_ROOT" \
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
  BUILD_SKIP_PREVIEW_ASSETS="$BUILD_SKIP_PREVIEW_ASSETS" \
  BUILD_SKIP_RENDER_SUMMARIES="$BUILD_SKIP_RENDER_SUMMARIES" \
  BUILD_SKIP_README="$BUILD_SKIP_README" \
  FINAL_IMAGE_SUBDIR="$FINAL_IMAGE_SUBDIR" \
  APPLY_SCENE_AFFINE="$APPLY_SCENE_AFFINE" \
  RENDER_FRAME_EXPORT_PROFILE="$RENDER_FRAME_EXPORT_PROFILE" \
  INSERT_RENDER_MODE="$INSERT_RENDER_MODE" \
  RENDER_WRITE_VIDEOS="$RENDER_WRITE_VIDEOS" \
  KEEP_RENDER="$KEEP_RENDER" \
  "$SINGLE_RUN_SCRIPT"
done

echo "[$(date '+%F %T')] build batch summary"
summary_cmd=(
  "$PY"
  src/build_random_insert_batch_summary.py
  --batch-root "$BATCH_ROOT"
  --batch-size "$BATCH_SIZE"
  --base-seed "$BASE_SEED"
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
