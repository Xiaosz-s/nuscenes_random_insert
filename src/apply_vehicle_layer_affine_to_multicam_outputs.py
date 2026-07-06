#!/usr/bin/env python3
"""Apply bilateral affine only to inserted vehicle layers, then composite over original RGB."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
DATA_ROOT = (
    WORKSPACE_ROOT
    / "00_dataset/vehicle_asset_replay/nuscenes_f050_random_insert_v003_rgb_composite_multicam_build_data"
)
OUTPUT_ROOT = PROJECT_ROOT / "output"
DEFAULT_RENDER_ROOT = OUTPUT_ROOT / "random_insert_dataset_v003_rgb_composite_scaled_allcams"
DEFAULT_WEIGHTS = DATA_ROOT / "nusences_generalization/bilateral_affine.pth.1"
DEFAULT_AFFINE_SCRIPT = SCRIPT_DIR / "apply_bilateral_affine.py"
DEFAULT_CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-root", type=Path, default=DEFAULT_RENDER_ROOT)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--affine-script", type=Path, default=DEFAULT_AFFINE_SCRIPT)
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--write-videos", action="store_true", default=True)
    parser.add_argument("--no-write-videos", dest="write_videos", action="store_false")
    return parser.parse_args()


def load_affine_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("apply_bilateral_affine", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load affine script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_video(frame_dir: Path, out_path: Path, fps: float) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "%06d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        check=True,
    )


def draw_bbox(image: np.ndarray, bbox: list[float], label: str, color: tuple[int, int, int]) -> np.ndarray:
    out = image.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
    cv2.putText(
        out,
        label,
        (max(0, x1), max(28, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        color,
        2,
        cv2.LINE_AA,
    )
    return out


def main() -> None:
    args = parse_args()
    render_root = args.render_root.expanduser().resolve()
    affine_script = args.affine_script.expanduser().resolve()
    weights = args.weights.expanduser().resolve()
    module = load_affine_module(affine_script)
    grids, num_grids = module.load_grids(weights, args.device)
    colors = [(30, 220, 255), (255, 170, 40), (80, 230, 120), (220, 110, 255)]

    outputs: dict[str, Any] = {}
    for camera in args.cameras:
        camera_dir = render_root / camera
        summary_path = camera_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        camera_index = int(summary["camera_index"])
        records = summary["render"]["per_frame"]
        gs_para_dir = Path(summary.get("gs_para_dir", DATA_ROOT / "gs_para")).expanduser().resolve()

        asset_affine_dir = camera_dir / "frames/asset_only_vehicle_affine"
        composite_dir = camera_dir / "frames/original_with_inserted_asset_vehicle_affine"
        bbox_dir = camera_dir / "frames/original_with_inserted_asset_vehicle_affine_bbox"
        for frame_dir in [asset_affine_dir, composite_dir, bbox_dir]:
            frame_dir.mkdir(parents=True, exist_ok=True)
            for old in frame_dir.glob("*.png"):
                old.unlink()

        for record in records:
            out_idx = int(record["output_index"])
            frame = int(record["frame"])
            idx = frame * 6 + camera_index
            if idx >= num_grids:
                idx = num_grids - 1
            name = f"{out_idx:06d}.png"
            asset_bgr = cv2.imread(str(camera_dir / "frames/asset_only" / name), cv2.IMREAD_COLOR)
            alpha_u8 = cv2.imread(str(camera_dir / "frames/asset_alpha" / name), cv2.IMREAD_GRAYSCALE)
            original_bgr = cv2.imread(
                str(gs_para_dir / "images" / f"{frame:03d}_{camera_index}.jpg"),
                cv2.IMREAD_COLOR,
            )
            if asset_bgr is None or alpha_u8 is None or original_bgr is None:
                raise FileNotFoundError(f"Missing frame input for {camera} {name}")

            asset_rgb = cv2.cvtColor(asset_bgr, cv2.COLOR_BGR2RGB)
            asset_tensor = module.to_tensor(asset_rgb, args.device)
            with torch.no_grad():
                asset_affine_rgb = module.to_uint8(module.apply_affine(asset_tensor, grids, idx, args.device))
            alpha = (alpha_u8.astype(np.float32) / 255.0)[..., None]
            original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
            composite_rgb = asset_affine_rgb.astype(np.float32) * alpha + original_rgb * (1.0 - alpha)
            composite_bgr = cv2.cvtColor(np.clip(composite_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            asset_affine_bgr = cv2.cvtColor(asset_affine_rgb, cv2.COLOR_RGB2BGR)

            bbox_bgr = composite_bgr.copy()
            for bbox_item in record.get("bboxes", []):
                insertion_index = int(bbox_item["insertion_index"])
                label = f"{insertion_index}:{bbox_item['asset_id']}"
                bbox_bgr = draw_bbox(
                    bbox_bgr,
                    bbox_item["bbox_2d_scaled"],
                    label,
                    colors[insertion_index % len(colors)],
                )

            cv2.imwrite(str(asset_affine_dir / name), asset_affine_bgr)
            cv2.imwrite(str(composite_dir / name), composite_bgr)
            cv2.imwrite(str(bbox_dir / name), bbox_bgr)
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

        composite_video = None
        bbox_video = None
        if args.write_videos:
            videos_dir = camera_dir / "videos"
            videos_dir.mkdir(parents=True, exist_ok=True)
            composite_video = videos_dir / "original_with_inserted_asset_vehicle_affine.mp4"
            bbox_video = videos_dir / "original_with_inserted_asset_vehicle_affine_bbox.mp4"
            write_video(composite_dir, composite_video, args.fps)
            write_video(bbox_dir, bbox_video, args.fps)

        summary["vehicle_layer_affine"] = {
            "background_affine": False,
            "vehicle_layer_affine": True,
            "weights": str(weights),
            "script": str(affine_script),
            "index_rule": "idx = frame * 6 + camera_index",
            "frame_dirs": {
                "asset_only_vehicle_affine": str(asset_affine_dir),
                "original_with_inserted_asset_vehicle_affine": str(composite_dir),
                "original_with_inserted_asset_vehicle_affine_bbox": str(bbox_dir),
            },
            "videos": {
                "original_with_inserted_asset_vehicle_affine": None if composite_video is None else str(composite_video),
                "original_with_inserted_asset_vehicle_affine_bbox": None if bbox_video is None else str(bbox_video),
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        outputs[camera] = summary["vehicle_layer_affine"]

    print(json.dumps({"render_root": str(render_root), "outputs": outputs}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
