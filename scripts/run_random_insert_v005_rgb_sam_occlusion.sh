#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY="${PY:-/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python}"
MANIFEST="${MANIFEST:-output/asset_manifest_13_665F_gs0p5x.json}"
RUN_TIMESTAMP="${RUN_TIMESTAMP:-$(date '+%Y%m%d_%H%M%S')}"
RUN_ROOT="${RUN_ROOT:-output/$RUN_TIMESTAMP}"
RENDER="${RENDER:-$RUN_ROOT/render}"
OUT="${OUT:-$RUN_ROOT/dataset}"
DATASET_ROOT="${DATASET_ROOT:-$ROOT_DIR/../00_dataset/vehicle_asset_replay/nuscenes_f050}"
GS_PARA_DIR="${GS_PARA_DIR:-$DATASET_ROOT/gs_para}"
SOURCE_ROOT="${SOURCE_ROOT:-$DATASET_ROOT}"
SAM_MASK_ROOT="${SAM_MASK_ROOT:-output/sam_vehicle_mask_tracks_f050}"
SAM2_PROJECT="${SAM2_PROJECT:-/home/yifan/0_test/SAM2}"
SAM_MODEL_ROOT="${SAM_MODEL_ROOT:-/home/yifan/0_test/00_dataset/model_assets/vehicle_mask_grounded_sam2}"
GROUNDING_MODEL="${GROUNDING_MODEL:-$SAM_MODEL_ROOT/checkpoints/grounding-dino-base}"
SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-$SAM_MODEL_ROOT/checkpoints/sam2/sam2.1_hiera_large.pt}"
SAM2_CONFIG="${SAM2_CONFIG:-configs/sam2.1/sam2.1_hiera_l.yaml}"
SAM_DEVICE="${SAM_DEVICE:-cuda}"
SAM_FRAMES="${SAM_FRAMES:-0:40}"
BUILD_SAM_MASKS="${BUILD_SAM_MASKS:-1}"
SAM_OVERWRITE="${SAM_OVERWRITE:-0}"
SAM_SAVE_DEBUG_OVERLAYS="${SAM_SAVE_DEBUG_OVERLAYS:-0}"
SEED="${SEED:-20260706}"
FPS="${FPS:-6.0}"
NUM_INSERTIONS="${NUM_INSERTIONS:-7}"
MIN_SUCCESSFUL_INSERTIONS="${MIN_SUCCESSFUL_INSERTIONS:-2}"
PLACEMENT_POLICY="${PLACEMENT_POLICY:-random_top_k}"
PLACEMENT_ATTEMPTS="${PLACEMENT_ATTEMPTS:-64}"
TOP_K="${TOP_K:-80}"
MIN_INSERT_CLEARANCE="${MIN_INSERT_CLEARANCE:-2.0}"
MAX_INSERT_BBOX_IOU="${MAX_INSERT_BBOX_IOU:-0.35}"
FRONT_OCCLUSION_MODE="${FRONT_OCCLUSION_MODE:-ignore}"
BUILD_SKIP_PREVIEW_ASSETS="${BUILD_SKIP_PREVIEW_ASSETS:-1}"
BUILD_SKIP_RENDER_SUMMARIES="${BUILD_SKIP_RENDER_SUMMARIES:-0}"
BUILD_SKIP_README="${BUILD_SKIP_README:-0}"
FINAL_IMAGE_SUBDIR="${FINAL_IMAGE_SUBDIR:-frames/original_with_inserted_asset_sam_occluded}"
RENDER_FRAME_EXPORT_PROFILE="${RENDER_FRAME_EXPORT_PROFILE:-composite_with_asset_layers}"
RENDER_WRITE_VIDEOS="${RENDER_WRITE_VIDEOS:-0}"
KEEP_RENDER="${KEEP_RENDER:-1}"
ASSET_COLOR_BRIGHTNESS="${ASSET_COLOR_BRIGHTNESS:-1.0}"
ASSET_COLOR_EXPOSURE="${ASSET_COLOR_EXPOSURE:-0.0}"
ASSET_COLOR_CONTRAST="${ASSET_COLOR_CONTRAST:-1.0}"
ASSET_COLOR_SATURATION="${ASSET_COLOR_SATURATION:-1.0}"
ASSET_COLOR_GAMMA="${ASSET_COLOR_GAMMA:-1.0}"
ASSET_COLOR_RGB_MULTIPLIER="${ASSET_COLOR_RGB_MULTIPLIER:-1.0 1.0 1.0}"
ASSET_COLOR_TUNING_CONFIG="${ASSET_COLOR_TUNING_CONFIG:-}"
read -r -a ASSET_COLOR_RGB_MULTIPLIER_ARGS <<< "$ASSET_COLOR_RGB_MULTIPLIER"
if [[ "${#ASSET_COLOR_RGB_MULTIPLIER_ARGS[@]}" -ne 3 ]]; then
  echo "ASSET_COLOR_RGB_MULTIPLIER must contain exactly 3 values, e.g. '1.0 0.98 0.95'" >&2
  exit 1
fi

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
require_file "$SAM2_CHECKPOINT"

echo "Project:       $ROOT_DIR"
echo "Python:        $PY"
echo "Manifest:      $MANIFEST"
echo "Dataset:       $DATASET_ROOT"
echo "gs_para:       $GS_PARA_DIR"
echo "Run timestamp: $RUN_TIMESTAMP"
echo "Run root:      $RUN_ROOT"
echo "Render:        $RENDER"
echo "Output:        $OUT"
echo "SAM masks:     $SAM_MASK_ROOT"
echo "SAM2 project:  $SAM2_PROJECT"
echo "Final image:   $FINAL_IMAGE_SUBDIR"
echo "Frame export:  $RENDER_FRAME_EXPORT_PROFILE"
echo "Seed:          $SEED"
echo "Insertions:    $NUM_INSERTIONS"
echo "Build masks:   $BUILD_SAM_MASKS"
echo "Asset color:   brightness=$ASSET_COLOR_BRIGHTNESS exposure=$ASSET_COLOR_EXPOSURE contrast=$ASSET_COLOR_CONTRAST saturation=$ASSET_COLOR_SATURATION gamma=$ASSET_COLOR_GAMMA rgb=(${ASSET_COLOR_RGB_MULTIPLIER_ARGS[*]})"
echo "Palette tune:  ${ASSET_COLOR_TUNING_CONFIG:-none}"
echo "Keep render:   $KEEP_RENDER"

rm -rf "$RENDER" "$OUT"

if [[ "$BUILD_SAM_MASKS" == "1" ]]; then
  echo "[$(date '+%F %T')] build/reuse SAM original-vehicle mask tracks"
  read -r -a SAM_FRAME_ARGS <<< "$SAM_FRAMES"
  sam_cmd=(
    "$PY"
    src/build_sam_vehicle_mask_tracks.py
    --gs-para-dir "$GS_PARA_DIR"
    --out-dir "$SAM_MASK_ROOT"
    --sam2-project "$SAM2_PROJECT"
    --grounding-model "$GROUNDING_MODEL"
    --sam2-checkpoint "$SAM2_CHECKPOINT"
    --sam2-config "$SAM2_CONFIG"
    --device "$SAM_DEVICE"
    --frames "${SAM_FRAME_ARGS[@]}"
    --cameras "${CAMERAS[@]}"
  )
  if [[ "$SAM_OVERWRITE" == "1" ]]; then
    sam_cmd+=(--overwrite)
  fi
  if [[ "$SAM_SAVE_DEBUG_OVERLAYS" == "1" ]]; then
    sam_cmd+=(--save-debug-overlays)
  fi
  "${sam_cmd[@]}"
fi

for cam in "${CAMERAS[@]}"; do
  require_file "$SAM_MASK_ROOT/$cam/index.json"
done

echo "[$(date '+%F %T')] select placement and render CAM_FRONT RGB composite"
front_cmd=(
  "$PY"
  src/render_gs_para_insert_multi_vehicle_sequence.py
  --gs-para-dir "$GS_PARA_DIR"
  --asset-manifest "$MANIFEST"
  --num-insertions "$NUM_INSERTIONS"
  --min-successful-insertions "$MIN_SUCCESSFUL_INSERTIONS"
  --shuffle-assets
  --seed "$SEED"
  --placement-policy "$PLACEMENT_POLICY"
  --placement-attempts "$PLACEMENT_ATTEMPTS"
  --candidate-random-top-k "$TOP_K"
  --min-insert-clearance "$MIN_INSERT_CLEARANCE"
  --max-insert-bbox-iou "$MAX_INSERT_BBOX_IOU"
  --front-occlusion-mode "$FRONT_OCCLUSION_MODE"
  --original-vehicle-occlusion-mode sam_mask
  --original-vehicle-mask-root "$SAM_MASK_ROOT"
  --camera CAM_FRONT
  --max-visible-frames 40
  --render-frame-mode all_frames
  --resolution-scale 1.0
  --fps "$FPS"
  --frame-export-profile "$RENDER_FRAME_EXPORT_PROFILE"
  --asset-color-brightness "$ASSET_COLOR_BRIGHTNESS"
  --asset-color-exposure "$ASSET_COLOR_EXPOSURE"
  --asset-color-contrast "$ASSET_COLOR_CONTRAST"
  --asset-color-saturation "$ASSET_COLOR_SATURATION"
  --asset-color-gamma "$ASSET_COLOR_GAMMA"
  --asset-color-rgb-multiplier "${ASSET_COLOR_RGB_MULTIPLIER_ARGS[@]}"
  --skip-scene
  --no-apply-affine
  --out-dir "$RENDER/CAM_FRONT"
)
if [[ "$RENDER_WRITE_VIDEOS" != "1" ]]; then
  front_cmd+=(--no-write-videos)
fi
if [[ -n "$ASSET_COLOR_TUNING_CONFIG" ]]; then
  front_cmd+=(--asset-color-tuning-config "$ASSET_COLOR_TUNING_CONFIG")
fi
"${front_cmd[@]}"

PLACEMENT="$RENDER/CAM_FRONT/placement_selection.json"
require_file "$PLACEMENT"

for cam in "${CAMERAS[@]:1}"; do
  echo "[$(date '+%F %T')] reuse placement and render $cam RGB composite"
  cam_cmd=(
    "$PY"
    src/render_gs_para_insert_multi_vehicle_sequence.py
    --gs-para-dir "$GS_PARA_DIR"
    --asset-manifest "$MANIFEST"
    --placement-json "$PLACEMENT"
    --num-insertions "$NUM_INSERTIONS"
    --min-successful-insertions "$MIN_SUCCESSFUL_INSERTIONS"
    --seed "$SEED"
    --placement-policy "$PLACEMENT_POLICY"
    --placement-attempts "$PLACEMENT_ATTEMPTS"
    --candidate-random-top-k "$TOP_K"
    --min-insert-clearance "$MIN_INSERT_CLEARANCE"
    --max-insert-bbox-iou "$MAX_INSERT_BBOX_IOU"
    --front-occlusion-mode "$FRONT_OCCLUSION_MODE"
    --original-vehicle-occlusion-mode sam_mask
    --original-vehicle-mask-root "$SAM_MASK_ROOT"
    --camera "$cam"
    --max-visible-frames 40
    --render-frame-mode all_frames
    --resolution-scale 1.0
    --fps "$FPS"
    --frame-export-profile "$RENDER_FRAME_EXPORT_PROFILE"
    --asset-color-brightness "$ASSET_COLOR_BRIGHTNESS"
    --asset-color-exposure "$ASSET_COLOR_EXPOSURE"
    --asset-color-contrast "$ASSET_COLOR_CONTRAST"
    --asset-color-saturation "$ASSET_COLOR_SATURATION"
    --asset-color-gamma "$ASSET_COLOR_GAMMA"
    --asset-color-rgb-multiplier "${ASSET_COLOR_RGB_MULTIPLIER_ARGS[@]}"
    --skip-scene
    --no-apply-affine
    --out-dir "$RENDER/$cam"
  )
  if [[ "$RENDER_WRITE_VIDEOS" != "1" ]]; then
    cam_cmd+=(--no-write-videos)
  fi
  if [[ -n "$ASSET_COLOR_TUNING_CONFIG" ]]; then
    cam_cmd+=(--asset-color-tuning-config "$ASSET_COLOR_TUNING_CONFIG")
  fi
  "${cam_cmd[@]}"
done

echo "[$(date '+%F %T')] build final multi-cam RGB dataset"
build_cmd=(
  "$PY"
  src/build_multicam_render_affine_dataset.py
  --source-root "$SOURCE_ROOT"
  --render-root "$RENDER"
  --out-dir "$OUT"
  --image-subdir "$FINAL_IMAGE_SUBDIR"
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
