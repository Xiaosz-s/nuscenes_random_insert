#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY="${PY:-/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python}"
PLACEMENT="${PLACEMENT:-output/20260703/random_insert_dataset_v001_render40/placement_selection.json}"
MANIFEST="${MANIFEST:-output/asset_manifest_13_665F_gs0p5x.json}"
RENDER="${RENDER:-output/random_insert_dataset_v003_rgb_composite_scaled_allcams_gs0p5x}"
OUT="${OUT:-output/random_insert_v003_rgb_composite_multicam_gs0p7x}"
FPS="${FPS:-6.0}"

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
require_file "$PLACEMENT"
require_file "$MANIFEST"

echo "Project:   $ROOT_DIR"
echo "Python:    $PY"
echo "Placement: $PLACEMENT"
echo "Manifest:  $MANIFEST"
echo "Render:    $RENDER"
echo "Output:    $OUT"

for cam in "${CAMERAS[@]}"; do
  echo "[$(date '+%F %T')] render $cam"
  "$PY" src/render_gs_para_insert_multi_vehicle_sequence.py \
    --asset-manifest "$MANIFEST" \
    --placement-json "$PLACEMENT" \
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

echo "[$(date '+%F %T')] build final dataset"
"$PY" src/build_multicam_render_affine_dataset.py \
  --render-root "$RENDER" \
  --out-dir "$OUT"

echo "[$(date '+%F %T')] verify"
find "$OUT/samples" -name '*.jpg' | wc -l
"$PY" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
for name in ["sample", "sample_data", "sample_annotation", "scene"]:
    path = out / "v1.0-trainval" / f"{name}.json"
    print(f"{name}: {len(json.load(open(path)))}")
PY

echo "Done: $OUT"
