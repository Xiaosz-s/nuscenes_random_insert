#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY="${PY:-/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python}"
MANIFEST="${MANIFEST:-output/asset_manifest_13_665F_gs0p5x.json}"
RENDER="${RENDER:-output/random_insert_dataset_v004_all_assets_random_grounded}"
OUT="${OUT:-output/random_insert_v004_all_assets_random_grounded_gs_render_multicam}"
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
FRONT_OCCLUSION_MODE="${FRONT_OCCLUSION_MODE:-ignore}"
BUILD_SKIP_PREVIEW_ASSETS="${BUILD_SKIP_PREVIEW_ASSETS:-1}"
BUILD_SKIP_RENDER_SUMMARIES="${BUILD_SKIP_RENDER_SUMMARIES:-1}"
BUILD_SKIP_README="${BUILD_SKIP_README:-1}"
FINAL_IMAGE_SUBDIR="${FINAL_IMAGE_SUBDIR:-frames/insert_render}"
APPLY_VEHICLE_LAYER_AFFINE="${APPLY_VEHICLE_LAYER_AFFINE:-0}"
APPLY_SCENE_AFFINE="${APPLY_SCENE_AFFINE:-0}"
RENDER_FRAME_EXPORT_PROFILE="${RENDER_FRAME_EXPORT_PROFILE:-auto}"
INSERT_RENDER_MODE="${INSERT_RENDER_MODE:-joint_scene_render}"
RENDER_WRITE_VIDEOS="${RENDER_WRITE_VIDEOS:-0}"
KEEP_RENDER="${KEEP_RENDER:-0}"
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
require_file "$SCENE_PLY"

if [[ "$FINAL_IMAGE_SUBDIR" == "frames/original_with_inserted_asset_vehicle_affine" || "$FINAL_IMAGE_SUBDIR" == "frames/original_with_inserted_asset_vehicle_affine_bbox" ]]; then
  APPLY_VEHICLE_LAYER_AFFINE=1
fi

if [[ "$RENDER_FRAME_EXPORT_PROFILE" == "auto" ]]; then
  case "$FINAL_IMAGE_SUBDIR" in
    frames/insert_render)
      RENDER_FRAME_EXPORT_PROFILE="insert_render_only"
      ;;
    frames/original_with_inserted_asset)
      RENDER_FRAME_EXPORT_PROFILE="composite_only"
      ;;
    frames/original_with_inserted_asset_vehicle_affine|frames/original_with_inserted_asset_vehicle_affine_bbox)
      RENDER_FRAME_EXPORT_PROFILE="vehicle_layer_affine_prep"
      ;;
    frames/insert_render_affine)
      RENDER_FRAME_EXPORT_PROFILE="insert_render_only"
      APPLY_SCENE_AFFINE=1
      ;;
    *)
      RENDER_FRAME_EXPORT_PROFILE="full"
      ;;
  esac
fi

if [[ "$APPLY_SCENE_AFFINE" == "1" && "$RENDER_FRAME_EXPORT_PROFILE" != "full" && "$RENDER_FRAME_EXPORT_PROFILE" != "insert_render_only" ]]; then
  echo "APPLY_SCENE_AFFINE=1 requires RENDER_FRAME_EXPORT_PROFILE=full or insert_render_only" >&2
  exit 1
fi

echo "Project:  $ROOT_DIR"
echo "Python:   $PY"
echo "Manifest: $MANIFEST"
echo "Dataset:  $DATASET_ROOT"
echo "gs_para:  $GS_PARA_DIR"
echo "Render:   $RENDER"
echo "Output:   $OUT"
echo "Final image source: $FINAL_IMAGE_SUBDIR"
echo "Frame export profile: $RENDER_FRAME_EXPORT_PROFILE"
echo "Insert render mode: $INSERT_RENDER_MODE"
echo "Seed:     $SEED"
echo "Target insertions: $NUM_INSERTIONS"
echo "Min successful:    $MIN_SUCCESSFUL_INSERTIONS"
echo "Policy:   $PLACEMENT_POLICY"
echo "Attempts: $PLACEMENT_ATTEMPTS"
echo "Front occlusion mode: $FRONT_OCCLUSION_MODE"
echo "Vehicle-layer affine: $APPLY_VEHICLE_LAYER_AFFINE"
echo "Scene affine: $APPLY_SCENE_AFFINE"
echo "Asset color: brightness=$ASSET_COLOR_BRIGHTNESS exposure=$ASSET_COLOR_EXPOSURE contrast=$ASSET_COLOR_CONTRAST saturation=$ASSET_COLOR_SATURATION gamma=$ASSET_COLOR_GAMMA rgb=(${ASSET_COLOR_RGB_MULTIPLIER_ARGS[*]})"
echo "Palette tune: ${ASSET_COLOR_TUNING_CONFIG:-none}"
echo "Write videos: $RENDER_WRITE_VIDEOS"
echo "Keep render: $KEEP_RENDER"

rm -rf "$RENDER" "$OUT"

echo "[$(date '+%F %T')] select placement and render CAM_FRONT"
front_cmd=(
  "$PY"
  src/render_gs_para_insert_multi_vehicle_sequence.py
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
  --front-occlusion-mode "$FRONT_OCCLUSION_MODE" \
  --camera CAM_FRONT \
  --max-visible-frames 40 \
  --render-frame-mode all_frames \
  --resolution-scale 1.0 \
  --fps "$FPS" \
  --frame-export-profile "$RENDER_FRAME_EXPORT_PROFILE" \
  --insert-render-mode "$INSERT_RENDER_MODE" \
  --asset-color-brightness "$ASSET_COLOR_BRIGHTNESS" \
  --asset-color-exposure "$ASSET_COLOR_EXPOSURE" \
  --asset-color-contrast "$ASSET_COLOR_CONTRAST" \
  --asset-color-saturation "$ASSET_COLOR_SATURATION" \
  --asset-color-gamma "$ASSET_COLOR_GAMMA" \
  --asset-color-rgb-multiplier "${ASSET_COLOR_RGB_MULTIPLIER_ARGS[@]}" \
  --out-dir "$RENDER/CAM_FRONT"
)
if [[ "$RENDER_WRITE_VIDEOS" != "1" ]]; then
  front_cmd+=(--no-write-videos)
fi
if [[ "$APPLY_SCENE_AFFINE" != "1" ]]; then
  front_cmd+=(--no-apply-affine)
fi
if [[ -n "$ASSET_COLOR_TUNING_CONFIG" ]]; then
  front_cmd+=(--asset-color-tuning-config "$ASSET_COLOR_TUNING_CONFIG")
fi
"${front_cmd[@]}"

PLACEMENT="$RENDER/CAM_FRONT/placement_selection.json"
require_file "$PLACEMENT"

for cam in "${CAMERAS[@]:1}"; do
  echo "[$(date '+%F %T')] reuse placement and render $cam"
  cam_cmd=(
    "$PY"
    src/render_gs_para_insert_multi_vehicle_sequence.py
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
    --front-occlusion-mode "$FRONT_OCCLUSION_MODE" \
    --camera "$cam" \
    --max-visible-frames 40 \
    --render-frame-mode all_frames \
    --resolution-scale 1.0 \
    --fps "$FPS" \
    --frame-export-profile "$RENDER_FRAME_EXPORT_PROFILE" \
    --insert-render-mode "$INSERT_RENDER_MODE" \
    --asset-color-brightness "$ASSET_COLOR_BRIGHTNESS" \
    --asset-color-exposure "$ASSET_COLOR_EXPOSURE" \
    --asset-color-contrast "$ASSET_COLOR_CONTRAST" \
    --asset-color-saturation "$ASSET_COLOR_SATURATION" \
    --asset-color-gamma "$ASSET_COLOR_GAMMA" \
    --asset-color-rgb-multiplier "${ASSET_COLOR_RGB_MULTIPLIER_ARGS[@]}" \
    --out-dir "$RENDER/$cam"
  )
  if [[ "$RENDER_WRITE_VIDEOS" != "1" ]]; then
    cam_cmd+=(--no-write-videos)
  fi
  if [[ "$APPLY_SCENE_AFFINE" != "1" ]]; then
    cam_cmd+=(--no-apply-affine)
  fi
  if [[ -n "$ASSET_COLOR_TUNING_CONFIG" ]]; then
    cam_cmd+=(--asset-color-tuning-config "$ASSET_COLOR_TUNING_CONFIG")
  fi
  "${cam_cmd[@]}"
done

if [[ "$APPLY_VEHICLE_LAYER_AFFINE" == "1" ]]; then
  echo "[$(date '+%F %T')] apply vehicle-layer affine"
  affine_cmd=(
    "$PY"
    src/apply_vehicle_layer_affine_to_multicam_outputs.py
    --render-root "$RENDER" \
    --fps "$FPS"
  )
  if [[ "$RENDER_WRITE_VIDEOS" != "1" ]]; then
    affine_cmd+=(--no-write-videos)
  fi
  "${affine_cmd[@]}"
fi

echo "[$(date '+%F %T')] build final multi-cam dataset"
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
