#!/usr/bin/env python3
"""Insert a new static vehicle into free road space using gs_para geometry."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch

from render_gs_para_replacement_preview import (
    CAMERA_NAME_TO_INDEX,
    DEFAULT_ASSET_PLY,
    DEFAULT_GS_DIR,
    DEFAULT_GS_PARA_DIR,
    DEFAULT_SCENE_PLY,
    SceneWithReplacement,
    TransformedAsset,
    add_gaussian_splatting_to_path,
    coordinate_transform,
    infer_sh_degree,
    load_instances,
    load_intrinsic,
    make_render_camera,
    projected_bbox,
    rotation_offsets,
    tensor_to_bgr,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
DATA_ROOT = (
    WORKSPACE_ROOT
    / "00_dataset/vehicle_asset_replay/nuscenes_f050_random_insert_v003_rgb_composite_multicam_build_data"
)
OUTPUT_ROOT = PROJECT_ROOT / "output"
DEFAULT_OUT_DIR = OUTPUT_ROOT / "gs_para_insert_vehicle_auto_cam0"
DEFAULT_AFFINE_SCRIPT = SCRIPT_DIR / "apply_bilateral_affine.py"
DEFAULT_AFFINE_WEIGHTS = DATA_ROOT / "nusences_generalization/bilateral_affine.pth.1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gs-para-dir", type=Path, default=DEFAULT_GS_PARA_DIR)
    parser.add_argument("--gs-dir", type=Path, default=DEFAULT_GS_DIR)
    parser.add_argument("--scene-ply", type=Path, default=DEFAULT_SCENE_PLY)
    parser.add_argument("--asset-ply", type=Path, default=DEFAULT_ASSET_PLY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--camera", default="CAM_FRONT")
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--resolution-scale", type=float, default=1.0)
    parser.add_argument("--object-size", type=float, nargs=3, default=(5.36, 2.22, 1.80), metavar=("L", "W", "H"))
    parser.add_argument("--forward-range", type=float, nargs=3, default=(18.0, 150.0, 4.0), metavar=("START", "END", "STEP"))
    parser.add_argument("--lateral-offsets", type=float, nargs="+", default=(-9.0, -7.0, -5.0, -3.8, 3.8, 5.0, 7.0, 9.0))
    parser.add_argument("--min-ego-clearance", type=float, default=3.6)
    parser.add_argument("--min-vehicle-clearance", type=float, default=0.8)
    parser.add_argument("--max-vehicle-mask-overlap", type=float, default=0.02)
    parser.add_argument("--max-visible-frames", type=int, default=32)
    parser.add_argument("--asset-yaw-offset-deg", type=float, default=0.0)
    parser.add_argument("--asset-pitch-offset-deg", type=float, default=0.0)
    parser.add_argument("--asset-roll-offset-deg", type=float, default=90.0)
    parser.add_argument(
        "--scene-coordinate",
        choices=("lidar0_local", "camera0_local", "global", "translation0_local"),
        default="camera0_local",
    )
    parser.add_argument("--skip-scene", action="store_true")
    parser.add_argument("--scale-modifier", type=float, default=1.0)
    parser.add_argument("--white-background", action="store_true")
    parser.add_argument("--antialiasing", action="store_true")
    parser.add_argument("--apply-affine", action="store_true", default=True)
    parser.add_argument("--no-apply-affine", dest="apply_affine", action="store_false")
    return parser.parse_args()


def make_transform(center: np.ndarray, yaw: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mat[:3, 3] = center
    return mat


def box_corners_h(box_size: np.ndarray) -> np.ndarray:
    length, width, height = [float(v) for v in box_size]
    xs = (-length * 0.5, length * 0.5)
    ys = (-width * 0.5, width * 0.5)
    zs = (-height * 0.5, height * 0.5)
    return np.array([[x, y, z, 1.0] for x in xs for y in ys for z in zs], dtype=np.float64).T


def clipped_area(bbox: list[float], width: int, height: int) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, min(width, x2) - max(0.0, x1)) * max(0.0, min(height, y2) - max(0.0, y1))


def draw_bbox(image: np.ndarray, bbox: list[float], label: str, color=(30, 220, 255)) -> np.ndarray:
    out = image.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
    cv2.putText(out, label, (max(0, x1), max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color, 2, cv2.LINE_AA)
    return out


def make_panel(label: str, image: np.ndarray) -> np.ndarray:
    out = image.copy()
    height, width = out.shape[:2]
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (width, 48), (255, 255, 255), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
    cv2.putText(out, label, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
    return out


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


def load_lidar_poses(gs_para_dir: Path) -> list[tuple[int, np.ndarray]]:
    poses = []
    for path in sorted((gs_para_dir / "lidar_pose").glob("*.txt")):
        poses.append((int(path.stem), np.loadtxt(path, dtype=np.float64)))
    return poses


def collect_vehicle_centers(instances: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    for key, item in instances.items():
        if not item["class_name"].startswith("vehicle"):
            continue
        fa = item["frame_annotations"]
        for frame, obj_to_world, box_size in zip(fa["frame_idx"], fa["obj_to_world"], fa["box_size"]):
            obj = np.asarray(obj_to_world, dtype=np.float64)
            size = np.asarray(box_size, dtype=np.float64)
            records.append(
                {
                    "instance_index": int(key),
                    "frame": int(frame),
                    "class_name": item["class_name"],
                    "center": obj[:3, 3],
                    "radius": float(max(size[0], size[1]) * 0.5 + 2.0),
                    "box_size": size,
                }
            )
    return records


def project_candidate(
    gs_para_dir: Path,
    camera_index: int,
    frame: int,
    obj_to_world: np.ndarray,
    box_size: np.ndarray,
    intrinsic: np.ndarray,
    width: int,
    height: int,
) -> tuple[float, list[float]] | None:
    c2w = np.loadtxt(gs_para_dir / "extrinsics" / f"{frame:03d}_{camera_index}.txt", dtype=np.float64)
    world_to_camera = np.linalg.inv(c2w)
    bbox = projected_bbox(obj_to_world, box_size, world_to_camera, intrinsic)
    if bbox is None:
        return None
    area = clipped_area(bbox, width, height)
    if area <= 1000.0:
        return None
    x1, y1, x2, y2 = bbox
    if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
        return None
    return area, bbox


def bbox_mask_overlap(mask: np.ndarray, bbox: list[float]) -> float:
    height, width = mask.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    xa, ya = max(0, x1), max(0, y1)
    xb, yb = min(width, x2), min(height, y2)
    if xb <= xa or yb <= ya:
        return 0.0
    crop = mask[ya:yb, xa:xb]
    if crop.size == 0:
        return 0.0
    return float((crop > 0).mean())


def select_candidate(
    gs_para_dir: Path,
    camera_index: int,
    instances: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    intrinsic = load_intrinsic(gs_para_dir, camera_index)
    first_image = cv2.imread(str(gs_para_dir / "images" / f"000_{camera_index}.jpg"), cv2.IMREAD_COLOR)
    if first_image is None:
        raise FileNotFoundError(gs_para_dir / "images" / f"000_{camera_index}.jpg")
    height, width = first_image.shape[:2]

    c2w0 = np.loadtxt(gs_para_dir / "extrinsics" / f"000_{camera_index}.txt", dtype=np.float64)
    origin = c2w0[:3, 3]
    forward = c2w0[:3, 2].copy()
    forward[2] = 0.0
    forward /= np.linalg.norm(forward)
    right = c2w0[:3, 0].copy()
    right[2] = 0.0
    right /= np.linalg.norm(right)
    road_yaw = math.atan2(forward[1], forward[0])

    lidar_poses = load_lidar_poses(gs_para_dir)
    ego_centers = np.asarray([pose[:3, 3] for _, pose in lidar_poses], dtype=np.float64)
    all_frames = [frame for frame, _ in lidar_poses]
    vehicle_records = collect_vehicle_centers(instances)
    box_size = np.asarray(args.object_size, dtype=np.float64)
    start, end, step = args.forward_range

    candidates = []
    for forward_distance in np.arange(start, end + 1e-6, step):
        for lateral in args.lateral_offsets:
            center = origin + forward * forward_distance + right * lateral
            center = center.astype(np.float64)
            center[2] = box_size[2] * 0.5
            ego_clearance = float(np.linalg.norm(ego_centers[:, :2] - center[:2], axis=1).min())
            if ego_clearance < args.min_ego_clearance:
                continue
            vehicle_clearance = 1e9
            nearest_vehicle = None
            for record in vehicle_records:
                clearance = float(np.linalg.norm(record["center"][:2] - center[:2]) - record["radius"])
                if clearance < vehicle_clearance:
                    vehicle_clearance = clearance
                    nearest_vehicle = record
            if vehicle_clearance < args.min_vehicle_clearance:
                continue
            obj_to_world = make_transform(center, road_yaw)
            visible = []
            for frame in all_frames:
                projection = project_candidate(gs_para_dir, camera_index, frame, obj_to_world, box_size, intrinsic, width, height)
                if projection is None:
                    continue
                area, bbox = projection
                if 3000.0 <= area <= 250000.0:
                    mask_path = gs_para_dir / "dynamic_masks" / "vehicle" / f"{frame:03d}_{camera_index}.png"
                    vehicle_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                    if vehicle_mask is None:
                        mask_overlap = 0.0
                    else:
                        mask_overlap = bbox_mask_overlap(vehicle_mask, bbox)
                    if mask_overlap > args.max_vehicle_mask_overlap:
                        continue
                    visible.append({"frame": frame, "area": float(area), "bbox": bbox, "vehicle_mask_overlap": mask_overlap})
            if not visible:
                continue
            areas = np.asarray([item["area"] for item in visible], dtype=np.float64)
            first_visible = visible[0]["frame"]
            score = (
                len(visible) * 1000.0
                + min(vehicle_clearance, 10.0) * 100.0
                + min(ego_clearance, 15.0) * 50.0
                + float(areas.mean()) / 500.0
                - abs(float(lateral)) * 20.0
                - first_visible * 10.0
            )
            candidates.append(
                {
                    "score": float(score),
                    "center_world": center.tolist(),
                    "yaw_world_deg": math.degrees(road_yaw),
                    "forward_distance_m": float(forward_distance),
                    "lateral_offset_m": float(lateral),
                    "ego_clearance_m": float(ego_clearance),
                    "vehicle_clearance_m": float(vehicle_clearance),
                    "nearest_vehicle": None
                    if nearest_vehicle is None
                    else {
                        "instance_index": nearest_vehicle["instance_index"],
                        "frame": nearest_vehicle["frame"],
                        "class_name": nearest_vehicle["class_name"],
                    },
                    "num_visible_frames": len(visible),
                    "visible_frames": visible,
                    "obj_to_world": obj_to_world.tolist(),
                    "box_size_lwh": box_size.tolist(),
                }
            )
    if not candidates:
        raise RuntimeError("No valid insertion candidate found.")
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return {
        "selected": candidates[0],
        "top_candidates": candidates[:50],
        "camera_origin_world": origin.tolist(),
        "camera_forward_world_xy": forward.tolist(),
        "camera_right_world_xy": right.tolist(),
    }


def draw_topdown(out_path: Path, selection: dict[str, Any], gs_para_dir: Path, instances: dict[str, Any]) -> None:
    selected = selection["selected"]
    lidar_poses = load_lidar_poses(gs_para_dir)
    ego = np.asarray([pose[:3, 3] for _, pose in lidar_poses], dtype=np.float64)
    vehicle_records = collect_vehicle_centers(instances)
    center = np.asarray(selected["center_world"], dtype=np.float64)
    pts = [ego[:, :2], center[None, :2]]
    for record in vehicle_records:
        if record["frame"] in selected["visible_frames"][0].values():
            pts.append(record["center"][None, :2])
    all_xy = np.concatenate(pts, axis=0)
    min_xy = all_xy.min(axis=0) - 20.0
    max_xy = all_xy.max(axis=0) + 20.0
    scale = 5.0
    width = int(max(600, (max_xy[0] - min_xy[0]) * scale))
    height = int(max(420, (max_xy[1] - min_xy[1]) * scale))
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)

    def xy_to_px(xy: np.ndarray) -> tuple[int, int]:
        x = int((xy[0] - min_xy[0]) * scale)
        y = int(height - 1 - (xy[1] - min_xy[1]) * scale)
        return x, y

    for a, b in zip(ego[:-1], ego[1:]):
        cv2.line(canvas, xy_to_px(a[:2]), xy_to_px(b[:2]), (80, 80, 80), 2, cv2.LINE_AA)
    for record in vehicle_records:
        xy = record["center"][:2]
        if np.linalg.norm(xy - center[:2]) < 45.0:
            cv2.circle(canvas, xy_to_px(xy), 3, (180, 180, 180), -1, cv2.LINE_AA)
    cv2.circle(canvas, xy_to_px(center[:2]), 9, (0, 180, 255), -1, cv2.LINE_AA)
    cv2.putText(canvas, "ego trajectory", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 80), 2, cv2.LINE_AA)
    cv2.putText(canvas, "inserted vehicle", (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 120, 220), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)


def render_sequence(args: argparse.Namespace, selection: dict[str, Any]) -> dict[str, Any]:
    gs_para_dir = args.gs_para_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    camera_index = CAMERA_NAME_TO_INDEX.get(args.camera, None)
    if camera_index is None:
        camera_index = int(args.camera)

    local_from_world, coordinate_assumption = coordinate_transform(gs_para_dir, args.scene_coordinate)
    intrinsic_full = load_intrinsic(gs_para_dir, camera_index)
    asset_offset_rotation = rotation_offsets(
        args.asset_yaw_offset_deg,
        args.asset_pitch_offset_deg,
        args.asset_roll_offset_deg,
    )
    asset_to_world = np.asarray(selection["selected"]["obj_to_world"], dtype=np.float64)
    box_size = np.asarray(selection["selected"]["box_size_lwh"], dtype=np.float64)
    visible_frames = [item["frame"] for item in selection["selected"]["visible_frames"]]
    if args.max_visible_frames > 0:
        visible_frames = visible_frames[: args.max_visible_frames]

    add_gaussian_splatting_to_path(args.gs_dir.expanduser().resolve())
    from gaussian_renderer import GaussianModel, render

    asset_ply = args.asset_ply.expanduser().resolve()
    asset_sh_degree = infer_sh_degree(asset_ply)
    asset_model = GaussianModel(asset_sh_degree)
    asset_model.load_ply(str(asset_ply))
    asset_extent = (asset_model._xyz.detach().max(dim=0).values - asset_model._xyz.detach().min(dim=0).values).cpu().numpy()
    asset_scale = float(box_size[0] / max(float(asset_extent[0]), 1e-8))

    scene_model = None
    if not args.skip_scene:
        scene_ply = args.scene_ply.expanduser().resolve()
        scene_sh_degree = infer_sh_degree(scene_ply)
        if scene_sh_degree != asset_sh_degree:
            raise ValueError(f"SH degree mismatch: scene={scene_sh_degree}, asset={asset_sh_degree}")
        scene_model = GaussianModel(scene_sh_degree)
        scene_model.load_ply(str(scene_ply))

    frame_dirs = {
        "original_bbox": out_dir / "frames/original_bbox",
        "asset_only": out_dir / "frames/asset_only",
        "asset_alpha": out_dir / "frames/asset_alpha",
        "composite": out_dir / "frames/original_with_inserted_asset",
        "composite_bbox": out_dir / "frames/original_with_inserted_asset_bbox",
        "comparison": out_dir / "frames/comparison",
    }
    if scene_model is not None:
        frame_dirs["scene_only"] = out_dir / "frames/scene_only"
        frame_dirs["insert_render"] = out_dir / "frames/insert_render"
    for path in frame_dirs.values():
        path.mkdir(parents=True, exist_ok=True)
        for old in path.glob("*.png"):
            old.unlink()

    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=args.antialiasing)
    bg_black = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    bg_white = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")
    bg_scene = bg_white if args.white_background else bg_black

    records = []
    for out_index, frame in enumerate(visible_frames):
        image_path = gs_para_dir / "images" / f"{frame:03d}_{camera_index}.jpg"
        original_full = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if original_full is None:
            raise FileNotFoundError(image_path)
        full_height, full_width = original_full.shape[:2]
        c2w_world = np.loadtxt(gs_para_dir / "extrinsics" / f"{frame:03d}_{camera_index}.txt", dtype=np.float64)
        world_to_camera_world = np.linalg.inv(c2w_world)
        bbox = projected_bbox(asset_to_world, box_size, world_to_camera_world, intrinsic_full)
        if bbox is None:
            continue

        width = int(round(full_width * args.resolution_scale))
        height = int(round(full_height * args.resolution_scale))
        intrinsic = intrinsic_full.copy()
        intrinsic[0, :] *= args.resolution_scale
        intrinsic[1, :] *= args.resolution_scale
        if args.resolution_scale != 1.0:
            original = cv2.resize(original_full, (width, height), interpolation=cv2.INTER_AREA)
            bbox_scaled = [v * args.resolution_scale for v in bbox]
        else:
            original = original_full
            bbox_scaled = bbox

        c2w_local = local_from_world @ c2w_world
        world_to_camera_local = np.linalg.inv(c2w_local)
        asset_to_local = local_from_world @ asset_to_world
        asset_rotation = asset_to_local[:3, :3] @ asset_offset_rotation
        asset_translation = asset_to_local[:3, 3]
        camera = make_render_camera(world_to_camera_local, width, height, intrinsic)

        asset_only = TransformedAsset(asset_model, asset_rotation, asset_translation, asset_scale)
        asset_black = render(camera, asset_only, pipe, bg_black, scaling_modifier=args.scale_modifier)["render"]
        torch.cuda.synchronize()
        asset_white = render(camera, asset_only, pipe, bg_white, scaling_modifier=args.scale_modifier)["render"]
        torch.cuda.synchronize()

        asset_black_rgb = asset_black.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        asset_white_rgb = asset_white.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        alpha = 1.0 - np.mean(asset_white_rgb - asset_black_rgb, axis=2, keepdims=True)
        alpha = np.clip(alpha, 0.0, 1.0)
        asset_rgb = np.divide(asset_black_rgb, np.maximum(alpha, 1e-4), out=np.zeros_like(asset_black_rgb), where=alpha > 1e-4)
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        composite_rgb = asset_rgb * alpha + original_rgb * (1.0 - alpha)
        composite_bgr = cv2.cvtColor((np.clip(composite_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        asset_only_bgr = cv2.cvtColor((np.clip(asset_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        alpha_u8 = (np.clip(alpha[..., 0], 0.0, 1.0) * 255.0).astype(np.uint8)

        label = f"inserted vehicle f{frame:03d}"
        original_bbox = draw_bbox(original, bbox_scaled, label)
        composite_bbox = draw_bbox(composite_bgr, bbox_scaled, label)

        name = f"{out_index:06d}.png"
        cv2.imwrite(str(frame_dirs["original_bbox"] / name), original_bbox)
        cv2.imwrite(str(frame_dirs["asset_only"] / name), asset_only_bgr)
        cv2.imwrite(str(frame_dirs["asset_alpha"] / name), alpha_u8)
        cv2.imwrite(str(frame_dirs["composite"] / name), composite_bgr)
        cv2.imwrite(str(frame_dirs["composite_bbox"] / name), composite_bbox)

        panels = [make_panel("original", original_bbox)]
        if scene_model is not None:
            insert_scene = SceneWithReplacement(scene_model, asset_model, asset_rotation, asset_translation, asset_scale)
            scene_render = render(camera, scene_model, pipe, bg_scene, scaling_modifier=args.scale_modifier)["render"]
            torch.cuda.synchronize()
            insert_render = render(camera, insert_scene, pipe, bg_scene, scaling_modifier=args.scale_modifier)["render"]
            torch.cuda.synchronize()
            scene_bgr = tensor_to_bgr(scene_render)
            insert_bgr = tensor_to_bgr(insert_render)
            cv2.imwrite(str(frame_dirs["scene_only"] / name), scene_bgr)
            cv2.imwrite(str(frame_dirs["insert_render"] / name), insert_bgr)
            panels.extend([make_panel("scene render", scene_bgr), make_panel("insert render", insert_bgr)])
            del insert_scene, scene_render, insert_render
        panels.append(make_panel("asset composite", composite_bbox))
        cv2.imwrite(str(frame_dirs["comparison"] / name), np.concatenate(panels, axis=1))

        area = clipped_area(bbox, full_width, full_height)
        records.append({"output_index": out_index, "frame": frame, "bbox_2d": bbox, "bbox_area": area})
        print(f"[{out_index + 1}/{len(visible_frames)}] frame={frame:03d} bbox_area={area:.1f}")

        del asset_only, asset_black, asset_white
        torch.cuda.empty_cache()

    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    video_outputs = {}
    for key in ["composite_bbox", "comparison", "insert_render", "scene_only"]:
        if key not in frame_dirs:
            continue
        video_path = videos_dir / f"{key}.mp4"
        write_video(frame_dirs[key], video_path, args.fps)
        video_outputs[key] = str(video_path)

    return {
        "frame_dirs": {key: str(path) for key, path in frame_dirs.items()},
        "videos": video_outputs,
        "per_frame": records,
        "asset_scale": asset_scale,
        "asset_gaussian_scale": asset_scale,
        "asset_extent_xyz_before_scale": asset_extent.tolist(),
        "coordinate_assumption": coordinate_assumption,
    }


def apply_affine_outputs(args: argparse.Namespace, summary: dict[str, Any]) -> dict[str, str]:
    if args.skip_scene:
        return {}
    out_dir = args.out_dir.expanduser().resolve()
    camera_index = CAMERA_NAME_TO_INDEX.get(args.camera, None)
    if camera_index is None:
        camera_index = int(args.camera)
    outputs: dict[str, Any] = {}
    wrote_any_video = False
    videos_dir = out_dir / "videos"
    if args.write_videos:
        videos_dir.mkdir(parents=True, exist_ok=True)
    for render_name in ("scene_only", "insert_render"):
        src_dir = out_dir / "frames" / render_name
        if not src_dir.exists():
            continue
        dst_dir = out_dir / "frames" / f"{render_name}_affine"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for old in dst_dir.glob("*.png"):
            old.unlink()
        for record in summary["render"]["per_frame"]:
            idx = int(record["output_index"])
            frame = int(record["frame"])
            subprocess.run(
                [
                    "/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python",
                    str(DEFAULT_AFFINE_SCRIPT),
                    "image",
                    "--weights",
                    str(DEFAULT_AFFINE_WEIGHTS),
                    "--input",
                    str(src_dir / f"{idx:06d}.png"),
                    "--output",
                    str(dst_dir / f"{idx:06d}.png"),
                    "--frame",
                    str(frame),
                    "--cam",
                    str(camera_index),
                ],
                check=True,
            )
        if args.write_videos:
            video_path = videos_dir / f"{render_name}_affine.mp4"
            write_video(dst_dir, video_path, args.fps)
            outputs[f"{render_name}_affine"] = str(video_path)
            wrote_any_video = True
        else:
            outputs[f"{render_name}_affine"] = None

    comparison_requirements = [
        out_dir / "frames/original_bbox",
        out_dir / "frames/scene_only_affine",
        out_dir / "frames/insert_render_affine",
        out_dir / "frames/original_with_inserted_asset_bbox",
    ]
    if all(path.exists() for path in comparison_requirements):
        comparison_dir = out_dir / "frames/comparison_affine"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        for old in comparison_dir.glob("*.png"):
            old.unlink()
        for record in summary["render"]["per_frame"]:
            idx = int(record["output_index"])
            name = f"{idx:06d}.png"
            panels = []
            for label, rel in [
                ("original", f"frames/original_bbox/{name}"),
                ("scene affine", f"frames/scene_only_affine/{name}"),
                ("insert affine", f"frames/insert_render_affine/{name}"),
                ("asset composite", f"frames/original_with_inserted_asset_bbox/{name}"),
            ]:
                img = cv2.imread(str(out_dir / rel), cv2.IMREAD_COLOR)
                if img is None:
                    raise FileNotFoundError(out_dir / rel)
                panels.append(make_panel(label, img))
            cv2.imwrite(str(comparison_dir / name), np.concatenate(panels, axis=1))
        if args.write_videos:
            comparison_video = videos_dir / "comparison_affine.mp4"
            write_video(comparison_dir, comparison_video, args.fps)
            outputs["comparison_affine"] = str(comparison_video)
            wrote_any_video = True
        else:
            outputs["comparison_affine"] = None

    if not wrote_any_video and args.write_videos:
        outputs.setdefault("videos_dir", str(videos_dir))
    return outputs


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gs_para_dir = args.gs_para_dir.expanduser().resolve()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    torch.cuda.set_device(0)
    torch.set_grad_enabled(False)

    camera_index = CAMERA_NAME_TO_INDEX.get(args.camera, None)
    if camera_index is None:
        camera_index = int(args.camera)
    instances, _ = load_instances(gs_para_dir)

    selection = select_candidate(gs_para_dir, camera_index, instances, args)
    (out_dir / "placement_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    draw_topdown(out_dir / "placement_topdown.png", selection, gs_para_dir, instances)

    render_summary = render_sequence(args, selection)
    summary = {
        "task": "insert_new_vehicle_auto_free_space",
        "gs_para_dir": str(gs_para_dir),
        "camera_index": camera_index,
        "camera": next((name for name, idx in CAMERA_NAME_TO_INDEX.items() if idx == camera_index), str(camera_index)),
        "asset_ply": str(args.asset_ply.expanduser().resolve()),
        "asset_rotation_offset_deg": {
            "yaw": args.asset_yaw_offset_deg,
            "pitch": args.asset_pitch_offset_deg,
            "roll": args.asset_roll_offset_deg,
        },
        "constraints": {
            "min_ego_clearance_m": args.min_ego_clearance,
            "min_vehicle_clearance_m": args.min_vehicle_clearance,
            "max_vehicle_mask_overlap": args.max_vehicle_mask_overlap,
            "object_size_lwh": list(args.object_size),
        },
        "placement": selection["selected"],
        "top_candidates_count": len(selection["top_candidates"]),
        "render": render_summary,
    }
    if args.apply_affine:
        summary["affine_videos"] = apply_affine_outputs(args, summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(out_dir / "summary.json"), "videos": render_summary["videos"], "affine_videos": summary.get("affine_videos", {})}, indent=2))


if __name__ == "__main__":
    main()
