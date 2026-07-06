#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY="${PY:-/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python}"
MANIFEST="${MANIFEST:-output/asset_manifest_13_665F_gs0p5x.json}"
RENDER="${RENDER:-output/random_insert_dataset_v004_all_assets_random_grounded}"
OUT="${OUT:-output/random_insert_v004_all_assets_random_grounded_rgb_composite_multicam}"
DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/../00_dataset/vehicle_asset_replay/nuscenes_f050}"
GS_PARA_DIR="${GS_PARA_DIR:-$DATASET_ROOT/gs_para}"
SCENE_PLY="${SCENE_PLY:-$DATASET_ROOT/nusences_generalization/scene_full_f050.ply}"
SOURCE_ROOT="${SOURCE_ROOT:-$DATASET_ROOT}"
SEED="${SEED:-20260703}"
FPS="${FPS:-6.0}"
NUM_INSERTIONS="${NUM_INSERTIONS:-7}"
MIN_SUCCESSFUL_INSERTIONS="${MIN_SUCCESSFUL_INSERTIONS:-2}"
PLACEMENT_POLICY="${PLACEMENT_POLICY:-random_top_k}"
PLACEMENT_ATTEMPTS="${PLACEMENT_ATTEMPTS:-64}"
TOP_K="${TOP_K:-80}"
MIN_INSERT_CLEARANCE="${MIN_INSERT_CLEARANCE:-2.0}"
MAX_INSERT_BBOX_IOU="${MAX_INSERT_BBOX_IOU:-0.35}"
BUILD_SKIP_PREVIEW_ASSETS="${BUILD_SKIP_PREVIEW_ASSETS:-0}"
BUILD_SKIP_RENDER_SUMMARIES="${BUILD_SKIP_RENDER_SUMMARIES:-0}"
BUILD_SKIP_README="${BUILD_SKIP_README:-0}"
KEEP_RENDER="${KEEP_RENDER:-1}"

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

require_file "$PY"
require_file "$MANIFEST"
require_file "$SCENE_PLY"

echo "Project:  $ROOT_DIR"
echo "Python:   $PY"
echo "Manifest: $MANIFEST"
echo "Dataset:  $DATASET_ROOT"
echo "gs_para:  $GS_PARA_DIR"
echo "Render:   $RENDER"
echo "Output:   $OUT"
echo "Seed:     $SEED"
echo "Target insertions: $NUM_INSERTIONS"
echo "Min successful:    $MIN_SUCCESSFUL_INSERTIONS"
echo "Policy:   $PLACEMENT_POLICY"
echo "Attempts: $PLACEMENT_ATTEMPTS"
echo "Keep render: $KEEP_RENDER"

rm -rf "$RENDER" "$OUT"

echo "[$(date '+%F %T')] select placement and render CAM_FRONT"
"$PY" src/render_gs_para_insert_multi_vehicle_sequence.py \
  --gs-para-dir "$GS_PARA_DIR" \
  --scene-ply "$SCENE_PLY" \
  --asset-manifest "$MANIFEST" \
  --num-insertions "$NUM_INSERTIONS" \
  --min-successful-insertions "$MIN_SUCCESSFUL_INSERTIONS" \
  --shuffle-assets \
  --seed "$SEED" \
  --placement-policy "$PLACEMENT_POLICY" \
  --placement-attempts "$PLACEMENT_ATTEMPTS" \
  --candidate-random-top-k "$TOP_K" \
  --min-insert-clearance "$MIN_INSERT_CLEARANCE" \
  --max-insert-bbox-iou "$MAX_INSERT_BBOX_IOU" \
  --camera CAM_FRONT \
  --max-visible-frames 40 \
  --render-frame-mode all_frames \
  --resolution-scale 1.0 \
  --skip-scene \
  --fps "$FPS" \
  --out-dir "$RENDER/CAM_FRONT"

PLACEMENT="$RENDER/CAM_FRONT/placement_selection.json"
require_file "$PLACEMENT"

for cam in "${CAMERAS[@]:1}"; do
  echo "[$(date '+%F %T')] reuse placement and render $cam"
  "$PY" src/render_gs_para_insert_multi_vehicle_sequence.py \
    --gs-para-dir "$GS_PARA_DIR" \
    --scene-ply "$SCENE_PLY" \
    --asset-manifest "$MANIFEST" \
    --placement-json "$PLACEMENT" \
    --num-insertions "$NUM_INSERTIONS" \
    --min-successful-insertions "$MIN_SUCCESSFUL_INSERTIONS" \
    --seed "$SEED" \
    --placement-policy "$PLACEMENT_POLICY" \
    --placement-attempts "$PLACEMENT_ATTEMPTS" \
    --candidate-random-top-k "$TOP_K" \
    --min-insert-clearance "$MIN_INSERT_CLEARANCE" \
    --max-insert-bbox-iou "$MAX_INSERT_BBOX_IOU" \
    --camera "$cam" \
    --max-visible-frames 40 \
    --render-frame-mode all_frames \
    --resolution-scale 1.0 \
    --skip-scene \
    --fps "$FPS" \
    --out-dir "$RENDER/$cam"
done

echo "[$(date '+%F %T')] apply vehicle-layer affine"
"$PY" src/apply_vehicle_layer_affine_to_multicam_outputs.py \
  --render-root "$RENDER" \
  --fps "$FPS"

echo "[$(date '+%F %T')] build final multi-cam dataset"
build_cmd=(
  "$PY"
  src/build_multicam_render_affine_dataset.py
  --source-root "$SOURCE_ROOT"
  --render-root "$RENDER"
  --out-dir "$OUT"
)
if [[ "$BUILD_SKIP_PREVIEW_ASSETS" == "1" ]]; then
  build_cmd+=(--skip-preview-assets)
fi
if [[ "$BUILD_SKIP_RENDER_SUMMARIES" == "1" ]]; then
  build_cmd+=(--skip-render-summaries)
fi
if [[ "$BUILD_SKIP_README" == "1" ]]; then
  build_cmd+=(--skip-readme)
fi
"${build_cmd[@]}"

echo "[$(date '+%F %T')] verify"
find "$OUT/samples" -type f | wc -l
"$PY" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
for name in ["sample", "sample_data", "sample_annotation", "scene"]:
    path = out / "v1.0-trainval" / f"{name}.json"
    print(f"{name}: {len(json.load(open(path)))}")
PY

if [[ "$KEEP_RENDER" != "1" ]]; then
  echo "[$(date '+%F %T')] remove render root"
  rm -rf "$RENDER"
fi

echo "Done: $OUT"
