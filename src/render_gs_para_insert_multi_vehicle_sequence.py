#!/usr/bin/env python3
"""Insert multiple static vehicle assets into free road space using gs_para geometry."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from render_gs_para_replacement_preview import (
    CAMERA_NAME_TO_INDEX,
    DEFAULT_GS_DIR,
    DEFAULT_GS_PARA_DIR,
    DEFAULT_SCENE_PLY,
    add_gaussian_splatting_to_path,
    coordinate_transform,
    estimate_gaussian_base_radius,
    infer_sh_degree,
    load_instances,
    load_intrinsic,
    make_render_camera,
    matrix_to_quat_wxyz,
    projected_bbox,
    quat_mul_wxyz,
    rotation_offsets,
    scaled_asset_scaling_raw,
    tensor_to_bgr,
)
from render_gs_para_insert_vehicle_sequence import (
    apply_affine_outputs,
    bbox_mask_overlap,
    clipped_area,
    collect_vehicle_centers,
    draw_bbox,
    load_lidar_poses,
    make_panel,
    make_transform,
    write_video,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
DATA_ROOT = (
    WORKSPACE_ROOT
    / "00_dataset/vehicle_asset_replay/nuscenes_f050_random_insert_v003_rgb_composite_multicam_build_data"
)
ASSET_ROOT = WORKSPACE_ROOT / "00_dataset/self/Gauss_Vehicle_Assets/vehicle_assets"
OUTPUT_ROOT = PROJECT_ROOT / "output"
DEFAULT_ASSET_MANIFEST = ASSET_ROOT / "asset_manifest.json"
DEFAULT_OUT_DIR = OUTPUT_ROOT / "gs_para_insert_multi_vehicle_auto_cam0"


COLORS = [
    (30, 220, 255),
    (255, 170, 40),
    (80, 230, 120),
    (220, 110, 255),
    (60, 160, 255),
    (255, 90, 90),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gs-para-dir", type=Path, default=DEFAULT_GS_PARA_DIR)
    parser.add_argument("--gs-dir", type=Path, default=DEFAULT_GS_DIR)
    parser.add_argument("--scene-ply", type=Path, default=DEFAULT_SCENE_PLY)
    parser.add_argument("--asset-manifest", type=Path, default=DEFAULT_ASSET_MANIFEST)
    parser.add_argument("--asset-ids", nargs="*", default=None, help="Optional asset ids from asset_manifest.json.")
    parser.add_argument("--placement-json", type=Path, default=None, help="Reuse an existing placement_selection.json instead of selecting new positions.")
    parser.add_argument("--num-insertions", type=int, default=2)
    parser.add_argument("--shuffle-assets", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--placement-policy",
        choices=("greedy_best", "random_top_k"),
        default="greedy_best",
        help="greedy_best uses highest-score candidates; random_top_k samples among the top valid candidates.",
    )
    parser.add_argument("--placement-attempts", type=int, default=64)
    parser.add_argument("--candidate-random-top-k", type=int, default=40)
    parser.add_argument("--min-successful-insertions", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--camera", default="CAM_FRONT")
    parser.add_argument("--fps", type=float, default=6.0)
    parser.add_argument("--resolution-scale", type=float, default=1.0)
    parser.add_argument("--object-size", type=float, nargs=3, default=(5.36, 2.22, 1.80), metavar=("L", "W", "H"))
    parser.add_argument("--forward-range", type=float, nargs=3, default=(18.0, 150.0, 4.0), metavar=("START", "END", "STEP"))
    parser.add_argument(
        "--lateral-offsets",
        type=float,
        nargs="+",
        default=(-8.0, -6.5, -5.0, -3.8, -2.8, -1.8, 1.8, 2.8, 3.8, 5.0, 6.5, 8.0),
    )
    parser.add_argument("--min-ego-clearance", type=float, default=3.6)
    parser.add_argument("--min-vehicle-clearance", type=float, default=0.8)
    parser.add_argument("--min-insert-clearance", type=float, default=4.0)
    parser.add_argument("--max-insert-bbox-iou", type=float, default=0.35)
    parser.add_argument("--max-vehicle-mask-overlap", type=float, default=0.02)
    parser.add_argument("--road-boundary-filter", action="store_true", default=True)
    parser.add_argument("--no-road-boundary-filter", dest="road_boundary_filter", action="store_false")
    parser.add_argument("--road-boundary-forward-window", type=float, default=18.0)
    parser.add_argument("--road-boundary-neighbor-k", type=int, default=64)
    parser.add_argument("--road-boundary-min-neighbors", type=int, default=12)
    parser.add_argument("--road-boundary-tolerance", type=float, default=1.0)
    parser.add_argument("--road-boundary-width-factor", type=float, default=0.2)
    parser.add_argument("--min-bbox-area", type=float, default=3000.0)
    parser.add_argument("--max-bbox-area", type=float, default=250000.0)
    parser.add_argument(
        "--front-occlusion-mode",
        choices=("ignore", "filter", "filter_and_mask"),
        default="ignore",
        help=(
            "ignore: do not use existing-vehicle front occlusion for filtering or alpha masking; "
            "filter: use front occlusion only as a visibility filter; "
            "filter_and_mask: legacy behavior, also erase alpha inside front-vehicle bbox regions."
        ),
    )
    parser.add_argument("--front-depth-margin-m", type=float, default=0.75)
    parser.add_argument("--max-front-occlusion-ratio", type=float, default=0.55)
    parser.add_argument("--min-visible-bbox-ratio", type=float, default=0.30)
    parser.add_argument("--front-occluder-padding-px", type=int, default=4)
    parser.add_argument(
        "--original-vehicle-occlusion-mode",
        choices=("none", "sam_mask"),
        default="none",
        help="Use associated original-vehicle SAM masks to hide inserted asset pixels in RGB composite outputs.",
    )
    parser.add_argument(
        "--original-vehicle-mask-root",
        type=Path,
        default=None,
        help="Root containing CAM_*/index.json produced by build_sam_vehicle_mask_tracks.py.",
    )
    parser.add_argument(
        "--original-vehicle-mask-index",
        type=Path,
        default=None,
        help="Camera-specific index.json produced by build_sam_vehicle_mask_tracks.py.",
    )
    parser.add_argument("--original-vehicle-mask-alpha-threshold", type=float, default=0.02)
    parser.add_argument("--max-visible-frames", type=int, default=32)
    parser.add_argument(
        "--render-frame-mode",
        choices=("visible_union", "span", "all_frames"),
        default="visible_union",
        help="visible_union renders frames where any insertion is visible; span fills gaps between first/last visible frame; all_frames renders every gs_para image frame.",
    )
    parser.add_argument("--asset-yaw-offset-deg", type=float, default=0.0)
    parser.add_argument("--asset-pitch-offset-deg", type=float, default=0.0)
    parser.add_argument("--asset-roll-offset-deg", type=float, default=90.0)
    parser.add_argument(
        "--scene-coordinate",
        choices=("lidar0_local", "camera0_local", "global", "translation0_local"),
        default="camera0_local",
    )
    parser.add_argument(
        "--frame-export-profile",
        choices=("full", "insert_render_only", "composite_only", "composite_with_asset_layers", "vehicle_layer_affine_prep"),
        default="full",
        help=(
            "full writes debug/comparison frames and auxiliary outputs; "
            "insert_render_only keeps only full-scene insert renders; "
            "composite_only keeps only RGB composite frames; "
            "composite_with_asset_layers keeps RGB composite plus asset_only/asset_alpha for color tuning; "
            "vehicle_layer_affine_prep keeps only asset_only + asset_alpha for later vehicle-layer affine."
        ),
    )
    parser.add_argument(
        "--insert-render-mode",
        choices=("joint_scene_render", "layer_composite"),
        default="joint_scene_render",
        help=(
            "joint_scene_render merges inserted asset Gaussians into the scene Gaussian render for insert_render outputs; "
            "layer_composite keeps the legacy scene-render-plus-alpha-composite behavior."
        ),
    )
    parser.add_argument("--skip-scene", action="store_true")
    parser.add_argument("--scale-modifier", type=float, default=1.0)
    parser.add_argument("--white-background", action="store_true")
    parser.add_argument("--antialiasing", action="store_true")
    parser.add_argument(
        "--asset-color-brightness",
        type=float,
        default=1.0,
        help="Linear multiplier for inserted vehicle asset color. Values below 1.0 darken assets.",
    )
    parser.add_argument(
        "--asset-color-exposure",
        type=float,
        default=0.0,
        help="Exposure adjustment in stops for inserted vehicle assets.",
    )
    parser.add_argument("--asset-color-contrast", type=float, default=1.0)
    parser.add_argument("--asset-color-saturation", type=float, default=1.0)
    parser.add_argument(
        "--asset-color-gamma",
        type=float,
        default=1.0,
        help="Gamma applied to asset DC color. Values above 1.0 darken midtones.",
    )
    parser.add_argument(
        "--asset-color-rgb-multiplier",
        type=float,
        nargs=3,
        default=(1.0, 1.0, 1.0),
        metavar=("R", "G", "B"),
        help="Per-channel multipliers for inserted vehicle assets.",
    )
    parser.add_argument(
        "--asset-color-tuning-config",
        type=Path,
        default=None,
        help="JSON saved by preview_asset_palette_tuning.py for per-asset soft color-region tuning.",
    )
    parser.add_argument("--write-videos", action="store_true", default=True)
    parser.add_argument("--no-write-videos", dest="write_videos", action="store_false")
    parser.add_argument("--apply-affine", action="store_true", default=True)
    parser.add_argument("--no-apply-affine", dest="apply_affine", action="store_false")
    return parser.parse_args()


def resolve_project_path(path_value: str | Path, manifest_path: Path | None = None) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    candidate = WORKSPACE_ROOT / path
    if candidate.exists():
        return candidate.resolve()
    if manifest_path is not None:
        candidate = manifest_path.parent / path
        if candidate.exists():
            return candidate.resolve()
    return path.resolve()


def resolve_asset_manifest_path(
    asset: dict[str, Any],
    key: str,
    manifest_asset: dict[str, Any],
    manifest_path: Path,
) -> None:
    if key not in manifest_asset:
        return
    asset[key] = str(resolve_project_path(manifest_asset[key], manifest_path))


def load_asset_choices(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_path = args.asset_manifest.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = [item for item in manifest["assets"] if item.get("status") == "ready"]
    by_id = {item["asset_id"]: item for item in assets}
    if args.asset_ids:
        missing = [asset_id for asset_id in args.asset_ids if asset_id not in by_id]
        if missing:
            raise ValueError(f"Asset ids not found in manifest: {missing}")
        ordered = [copy.deepcopy(by_id[asset_id]) for asset_id in args.asset_ids]
    else:
        ordered = sorted(assets, key=lambda item: (int(item.get("gaussian_count") or 10**12), item["asset_id"]))
        ordered = [copy.deepcopy(item) for item in ordered]
        if args.shuffle_assets:
            rng = random.Random(args.seed)
            rng.shuffle(ordered)
    if not ordered:
        raise RuntimeError(f"No ready assets found in {manifest_path}")
    selected = []
    count = len(ordered) if not args.asset_ids else max(int(args.num_insertions), len(ordered))
    for index in range(count):
        item = copy.deepcopy(ordered[index % len(ordered)])
        item["mesh2splat_ply"] = str(resolve_project_path(item["mesh2splat_ply"], manifest_path))
        item["workspace_glb"] = str(resolve_project_path(item["workspace_glb"], manifest_path))
        selected.append(item)
    return selected, manifest


def permanent_asset_scale_multiplier(asset: dict[str, Any]) -> float:
    return float(asset.get("permanent_asset_scale_multiplier", 1.0) or 1.0)


def permanent_asset_gaussian_scale_multiplier(asset: dict[str, Any]) -> float:
    return float(asset.get("permanent_asset_gaussian_scale_multiplier", 1.0) or 1.0)


def permanent_asset_ground_offset_m(asset: dict[str, Any]) -> float:
    return float(asset.get("permanent_asset_ground_offset_m", 0.0) or 0.0)


def apply_manifest_asset_overrides(selection: dict[str, Any], manifest: dict[str, Any]) -> None:
    manifest_path = Path(manifest.get("_manifest_path", DEFAULT_ASSET_MANIFEST)).expanduser().resolve()
    assets_by_id = {item["asset_id"]: item for item in manifest.get("assets", [])}
    for item in selection.get("selected", []):
        asset = item.get("asset", {})
        manifest_asset = assets_by_id.get(asset.get("asset_id"))
        if not manifest_asset:
            continue
        for path_key in ("workspace_glb", "mesh2splat_ply", "mesh2splat_log", "views_dir", "contact_sheet"):
            resolve_asset_manifest_path(asset, path_key, manifest_asset, manifest_path)
        for value_key in (
            "group",
            "source_hint",
            "glb_size_bytes",
            "ply_size_bytes",
            "gaussian_count",
            "status",
            "default_asset_roll_offset_deg",
            "intended_use",
        ):
            if value_key in manifest_asset:
                asset[value_key] = copy.deepcopy(manifest_asset[value_key])
        asset["permanent_asset_scale_multiplier"] = permanent_asset_scale_multiplier(manifest_asset)
        asset["permanent_asset_gaussian_scale_multiplier"] = permanent_asset_gaussian_scale_multiplier(manifest_asset)
        asset["permanent_asset_ground_offset_m"] = permanent_asset_ground_offset_m(manifest_asset)
        apply_effective_box_size(item)


def apply_effective_box_size(item: dict[str, Any]) -> None:
    base_box = np.asarray(item.get("base_box_size_lwh", item["box_size_lwh"]), dtype=np.float64)
    multiplier = permanent_asset_scale_multiplier(item["asset"])
    ground_offset = permanent_asset_ground_offset_m(item["asset"])
    effective_box = base_box * multiplier
    center = np.asarray(item["center_world"], dtype=np.float64)
    center[2] = effective_box[2] * 0.5 + ground_offset
    obj_to_world = np.asarray(item["obj_to_world"], dtype=np.float64)
    obj_to_world[:3, 3] = center
    item["base_box_size_lwh"] = base_box.tolist()
    item["effective_box_size_lwh"] = effective_box.tolist()
    item["permanent_asset_ground_offset_m"] = ground_offset
    item["center_world"] = center.tolist()
    item["obj_to_world"] = obj_to_world.tolist()
    item["insert_radius_m"] = float(max(effective_box[0], effective_box[1]) * 0.5)


def set_render_asset_scale(item: dict[str, Any], extent: np.ndarray) -> None:
    base_box = np.asarray(item.get("base_box_size_lwh", item["box_size_lwh"]), dtype=np.float64)
    base_scale = float(base_box[0] / max(float(extent[0]), 1e-8))
    multiplier = permanent_asset_scale_multiplier(item["asset"])
    gaussian_multiplier = permanent_asset_gaussian_scale_multiplier(item["asset"])
    ground_offset = permanent_asset_ground_offset_m(item["asset"])
    item["base_asset_scale"] = base_scale
    item["permanent_asset_scale_multiplier"] = multiplier
    item["permanent_asset_gaussian_scale_multiplier"] = gaussian_multiplier
    item["permanent_asset_ground_offset_m"] = ground_offset
    item["asset_scale"] = base_scale * multiplier
    item["asset_gaussian_scale"] = item["asset_scale"] * gaussian_multiplier


SH_C0 = 0.28209479177387814


def asset_color_adjustment_from_args(args: argparse.Namespace) -> dict[str, Any]:
    rgb_multiplier = tuple(float(v) for v in args.asset_color_rgb_multiplier)
    return {
        "brightness": float(args.asset_color_brightness),
        "exposure": float(args.asset_color_exposure),
        "contrast": float(args.asset_color_contrast),
        "saturation": float(args.asset_color_saturation),
        "gamma": float(args.asset_color_gamma),
        "rgb_multiplier": rgb_multiplier,
    }


def is_identity_asset_color_adjustment(adjustment: dict[str, Any]) -> bool:
    return (
        abs(float(adjustment["brightness"]) - 1.0) < 1e-8
        and abs(float(adjustment["exposure"])) < 1e-8
        and abs(float(adjustment["contrast"]) - 1.0) < 1e-8
        and abs(float(adjustment["saturation"]) - 1.0) < 1e-8
        and abs(float(adjustment["gamma"]) - 1.0) < 1e-8
        and all(abs(float(v) - 1.0) < 1e-8 for v in adjustment["rgb_multiplier"])
    )


def saturation_matrix_torch(saturation: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    weights = torch.tensor([0.299, 0.587, 0.114], dtype=dtype, device=device)
    eye = torch.eye(3, dtype=dtype, device=device)
    return eye * float(saturation) + weights.view(1, 3) * (1.0 - float(saturation))


def apply_color_adjustment_to_rgb_tensor(rgb: torch.Tensor, adjustment: dict[str, Any]) -> torch.Tensor:
    brightness = float(adjustment["brightness"])
    exposure_scale = float(2.0 ** float(adjustment["exposure"]))
    contrast = float(adjustment["contrast"])
    saturation = float(adjustment["saturation"])
    gamma = max(float(adjustment["gamma"]), 1e-6)
    rgb_multiplier = torch.tensor(
        adjustment["rgb_multiplier"],
        dtype=rgb.dtype,
        device=rgb.device,
    ).view(1, 1, 3)

    rgb = rgb * (brightness * exposure_scale)
    rgb = (rgb - 0.5) * contrast + 0.5
    gray = (rgb * torch.tensor([0.299, 0.587, 0.114], dtype=rgb.dtype, device=rgb.device).view(1, 1, 3)).sum(
        dim=-1,
        keepdim=True,
    )
    rgb = gray + (rgb - gray) * saturation
    rgb = rgb * rgb_multiplier
    return torch.pow(torch.clamp(rgb, 0.0, 1.0), gamma)


def apply_color_adjustment_to_rest_tensor(features_rest: torch.Tensor, adjustment: dict[str, Any]) -> torch.Tensor:
    if features_rest.numel() == 0:
        return features_rest
    brightness = float(adjustment["brightness"])
    exposure_scale = float(2.0 ** float(adjustment["exposure"]))
    contrast = float(adjustment["contrast"])
    saturation = float(adjustment["saturation"])
    rgb_multiplier = torch.tensor(
        adjustment["rgb_multiplier"],
        dtype=features_rest.dtype,
        device=features_rest.device,
    ).view(1, 1, 3)
    matrix = saturation_matrix_torch(saturation, features_rest.device, features_rest.dtype)
    rest = torch.matmul(features_rest, matrix.t())
    rest = rest * (brightness * exposure_scale * contrast)
    return rest * rgb_multiplier


def normalize_color_adjustment(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw = raw or {}
    rgb_multiplier = raw.get("rgb_multiplier", raw.get("rgb", (1.0, 1.0, 1.0)))
    return {
        "brightness": float(raw.get("brightness", 1.0)),
        "exposure": float(raw.get("exposure", 0.0)),
        "contrast": float(raw.get("contrast", 1.0)),
        "saturation": float(raw.get("saturation", 1.0)),
        "gamma": float(raw.get("gamma", 1.0)),
        "rgb_multiplier": tuple(float(v) for v in rgb_multiplier),
    }


def apply_asset_palette_tuning_rules(
    rgb: torch.Tensor,
    features_rest: torch.Tensor,
    tuning: dict[str, Any] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not tuning:
        return rgb, features_rest
    rules = tuning.get("rules", [])
    if not rules:
        return rgb, features_rest

    match_rgb = rgb.detach()
    rest = features_rest
    for rule in rules:
        if not rule.get("enabled", True):
            continue
        source_rgb = rule.get("source_rgb")
        if not source_rgb or len(source_rgb) != 3:
            continue
        adjustment = normalize_color_adjustment(rule.get("adjustment"))
        center = torch.tensor(source_rgb, dtype=rgb.dtype, device=rgb.device).view(1, 1, 3)
        distance = torch.linalg.norm(match_rgb - center, dim=-1, keepdim=True)
        radius = max(float(rule.get("radius", 0.08)), 1e-6)
        softness = max(float(rule.get("softness", 0.08)), 1e-6)
        strength = float(np.clip(float(rule.get("strength", 1.0)), 0.0, 1.0))
        weight = 1.0 - torch.clamp((distance - radius) / softness, 0.0, 1.0)
        weight = (weight * weight * (3.0 - 2.0 * weight)) * strength

        adjusted_rgb = apply_color_adjustment_to_rgb_tensor(rgb, adjustment)
        rgb = rgb * (1.0 - weight) + adjusted_rgb * weight
        # Keep SH rest unchanged for palette rules. The DC term carries the base
        # vehicle color, while preserving SH rest avoids large temporary tensors
        # for multi-million-Gaussian assets and keeps view-dependent detail intact.
    return rgb, rest


def apply_asset_color_adjustment_to_sh(
    features_dc: torch.Tensor,
    features_rest: torch.Tensor,
    adjustment: dict[str, Any] | None,
    palette_tuning: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rgb = features_dc * SH_C0 + 0.5
    rest = features_rest
    if adjustment is not None and not is_identity_asset_color_adjustment(adjustment):
        rgb = apply_color_adjustment_to_rgb_tensor(rgb, adjustment)
        rest = apply_color_adjustment_to_rest_tensor(rest, adjustment)
    rgb, rest = apply_asset_palette_tuning_rules(rgb, rest, palette_tuning)
    adjusted_dc = (torch.clamp(rgb, 0.0, 1.0) - 0.5) / SH_C0
    return adjusted_dc, rest


def load_asset_color_tuning_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    config = json.loads(resolved.read_text(encoding="utf-8"))
    config["_config_path"] = str(resolved)
    return config


def asset_palette_tuning_for_asset(config: dict[str, Any], asset_id: str) -> dict[str, Any] | None:
    assets = config.get("assets", {})
    tuning = assets.get(asset_id)
    if tuning is None:
        tuning = assets.get("*")
    return tuning


def build_road_corridor_records(
    vehicle_records: list[dict[str, Any]],
    origin: np.ndarray,
    forward: np.ndarray,
    right: np.ndarray,
) -> list[dict[str, Any]]:
    origin_xy = origin[:2]
    forward_xy = forward[:2]
    right_xy = right[:2]
    records: list[dict[str, Any]] = []
    for record in vehicle_records:
        center = np.asarray(record["center"], dtype=np.float64)
        delta = center[:2] - origin_xy
        road_forward = float(delta @ forward_xy)
        road_lateral = float(delta @ right_xy)
        width = float(np.asarray(record["box_size"], dtype=np.float64)[1])
        records.append(
            {
                "instance_index": int(record["instance_index"]),
                "frame": int(record["frame"]),
                "class_name": record["class_name"],
                "road_forward_m": road_forward,
                "road_lateral_m": road_lateral,
                "half_width_m": width * 0.5,
            }
        )
    return records


def infer_local_road_corridor(
    forward_distance_m: float,
    road_records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not args.road_boundary_filter or not road_records:
        return None
    window = max(float(args.road_boundary_forward_window), 0.0)
    neighbors = [
        record
        for record in road_records
        if abs(float(record["road_forward_m"]) - float(forward_distance_m)) <= window
    ]
    min_neighbors = max(int(args.road_boundary_min_neighbors), 1)
    if len(neighbors) < min_neighbors:
        k = max(int(args.road_boundary_neighbor_k), min_neighbors)
        neighbors = sorted(
            road_records,
            key=lambda record: abs(float(record["road_forward_m"]) - float(forward_distance_m)),
        )[:k]
    if not neighbors:
        return None
    lateral_min = min(float(record["road_lateral_m"]) - float(record["half_width_m"]) for record in neighbors)
    lateral_max = max(float(record["road_lateral_m"]) + float(record["half_width_m"]) for record in neighbors)
    return {
        "lateral_min_m": float(lateral_min),
        "lateral_max_m": float(lateral_max),
        "neighbor_count": len(neighbors),
        "unique_instance_count": len({int(record["instance_index"]) for record in neighbors}),
    }


def road_corridor_clearance(candidate: dict[str, Any], args: argparse.Namespace) -> float:
    corridor = candidate.get("road_corridor")
    if not corridor:
        return 1e9
    box = np.asarray(candidate.get("effective_box_size_lwh", candidate["box_size_lwh"]), dtype=np.float64)
    # Keep the road-edge check soft so minor brushing remains acceptable.
    half_width = float(box[1]) * max(float(args.road_boundary_width_factor), 0.0) * 0.5
    lateral = float(candidate["lateral_offset_m"])
    left_edge = lateral - half_width
    right_edge = lateral + half_width
    return float(min(left_edge - float(corridor["lateral_min_m"]), float(corridor["lateral_max_m"]) - right_edge))


def box_corners_world(obj_to_world: np.ndarray, box_size: np.ndarray) -> np.ndarray:
    length, width, height = [float(v) for v in box_size]
    xs = (-length * 0.5, length * 0.5)
    ys = (-width * 0.5, width * 0.5)
    zs = (-height * 0.5, height * 0.5)
    corners_local = np.array([[x, y, z, 1.0] for x in xs for y in ys for z in zs], dtype=np.float64)
    return (obj_to_world @ corners_local.T).T[:, :3]


def bbox_area_2d(bbox: list[float]) -> float:
    return max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))


def bbox_intersection_area(a: list[float], b: list[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_coverage_ratio(bbox: list[float], occluder_bbox: list[float]) -> float:
    return float(bbox_intersection_area(bbox, occluder_bbox) / max(bbox_area_2d(bbox), 1e-9))


def project_box_geometry(
    obj_to_world: np.ndarray,
    box_size: np.ndarray,
    world_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    width: int,
    height: int,
) -> dict[str, Any] | None:
    bbox = projected_bbox(obj_to_world, box_size, world_to_camera, intrinsic)
    if bbox is None:
        return None
    area = clipped_area(bbox, width, height)
    if area <= 0.0:
        return None
    x1, y1, x2, y2 = bbox
    if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
        return None

    corners_world = box_corners_world(obj_to_world, box_size)
    corners_h = np.concatenate((corners_world, np.ones((corners_world.shape[0], 1), dtype=np.float64)), axis=1)
    corners_camera = (world_to_camera @ corners_h.T).T[:, :3]
    positive_depth = corners_camera[:, 2] > 0.1
    if not np.any(positive_depth):
        return None

    center_world_h = np.concatenate((np.asarray(obj_to_world[:3, 3], dtype=np.float64), [1.0]), axis=0)
    center_camera = world_to_camera @ center_world_h
    return {
        "bbox": [float(v) for v in bbox],
        "bbox_area": float(area),
        "depth_center_m": float(center_camera[2]),
        "depth_min_m": float(corners_camera[positive_depth, 2].min()),
        "depth_mean_m": float(corners_camera[positive_depth, 2].mean()),
    }


def load_world_to_camera_by_frame(
    gs_para_dir: Path,
    camera_index: int,
    frames: list[int],
) -> dict[int, np.ndarray]:
    world_to_camera_by_frame: dict[int, np.ndarray] = {}
    for frame in frames:
        c2w = np.loadtxt(gs_para_dir / "extrinsics" / f"{frame:03d}_{camera_index}.txt", dtype=np.float64)
        world_to_camera_by_frame[int(frame)] = np.linalg.inv(c2w)
    return world_to_camera_by_frame


def build_existing_vehicle_projection_index(
    instances: dict[str, Any],
    world_to_camera_by_frame: dict[int, np.ndarray],
    intrinsic: np.ndarray,
    width: int,
    height: int,
    min_bbox_area: float = 50.0,
) -> dict[int, list[dict[str, Any]]]:
    projected_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for key, item in instances.items():
        if not item["class_name"].startswith("vehicle"):
            continue
        annotations = item["frame_annotations"]
        for frame, obj_to_world_raw, box_size_raw in zip(
            annotations["frame_idx"],
            annotations["obj_to_world"],
            annotations["box_size"],
            strict=False,
        ):
            frame_i = int(frame)
            world_to_camera = world_to_camera_by_frame.get(frame_i)
            if world_to_camera is None:
                continue
            geometry = project_box_geometry(
                np.asarray(obj_to_world_raw, dtype=np.float64),
                np.asarray(box_size_raw, dtype=np.float64),
                world_to_camera,
                intrinsic,
                width,
                height,
            )
            if geometry is None or float(geometry["bbox_area"]) < float(min_bbox_area):
                continue
            projected_by_frame[frame_i].append(
                {
                    "instance_index": int(key),
                    "class_name": item["class_name"],
                    "bbox": geometry["bbox"],
                    "bbox_area": geometry["bbox_area"],
                    "depth_center_m": geometry["depth_center_m"],
                    "depth_min_m": geometry["depth_min_m"],
                    "depth_mean_m": geometry["depth_mean_m"],
                }
            )
    for records in projected_by_frame.values():
        records.sort(key=lambda record: (float(record["depth_min_m"]), -float(record["bbox_area"])))
    return dict(projected_by_frame)


def compute_candidate_clearances(
    center: np.ndarray,
    candidate_radius: float,
    ego_centers: np.ndarray,
    vehicle_records: list[dict[str, Any]],
) -> tuple[float, float, dict[str, Any] | None]:
    del candidate_radius
    ego_clearance = float(np.linalg.norm(ego_centers[:, :2] - center[:2], axis=1).min())
    vehicle_clearance = 1e9
    nearest_vehicle = None
    for record in vehicle_records:
        clearance = float(np.linalg.norm(record["center"][:2] - center[:2]) - record["radius"])
        if clearance < vehicle_clearance:
            vehicle_clearance = clearance
            nearest_vehicle = record
    return ego_clearance, vehicle_clearance, nearest_vehicle


def analyze_existing_vehicle_occlusion(
    bbox: list[float],
    candidate_depth_m: float,
    existing_records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    area = bbox_area_2d(bbox)
    if area <= 1e-9 or not existing_records:
        return {
            "existing_bbox_iou_max": 0.0,
            "existing_bbox_coverage_ratio": 0.0,
            "front_occlusion_ratio": 0.0,
            "visible_ratio_estimate": 1.0,
            "front_occluder_count": 0,
            "front_occluder_bboxes": [],
        }

    x1 = int(math.floor(float(bbox[0])))
    y1 = int(math.floor(float(bbox[1])))
    x2 = int(math.ceil(float(bbox[2])))
    y2 = int(math.ceil(float(bbox[3])))
    crop_w = max(1, x2 - x1)
    crop_h = max(1, y2 - y1)
    any_overlap_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    front_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)

    max_iou = 0.0
    front_boxes: list[list[float]] = []
    padding = max(int(args.front_occluder_padding_px), 0)
    for record in existing_records:
        record_bbox = record["bbox"]
        intersection = bbox_intersection_area(bbox, record_bbox)
        if intersection <= 0.0:
            continue
        max_iou = max(max_iou, bbox_iou(bbox, record_bbox))

        xa = max(x1, int(math.floor(float(record_bbox[0]))))
        ya = max(y1, int(math.floor(float(record_bbox[1]))))
        xb = min(x2, int(math.ceil(float(record_bbox[2]))))
        yb = min(y2, int(math.ceil(float(record_bbox[3]))))
        if xb > xa and yb > ya:
            any_overlap_mask[ya - y1 : yb - y1, xa - x1 : xb - x1] = 1

        if float(record["depth_min_m"]) + float(args.front_depth_margin_m) >= float(candidate_depth_m):
            continue
        front_boxes.append([float(v) for v in record_bbox])
        xa = max(x1, int(math.floor(float(record_bbox[0])) - padding))
        ya = max(y1, int(math.floor(float(record_bbox[1])) - padding))
        xb = min(x2, int(math.ceil(float(record_bbox[2])) + padding))
        yb = min(y2, int(math.ceil(float(record_bbox[3])) + padding))
        if xb > xa and yb > ya:
            front_mask[ya - y1 : yb - y1, xa - x1 : xb - x1] = 1

    existing_bbox_coverage_ratio = float(any_overlap_mask.mean())
    front_occlusion_ratio = float(front_mask.mean())
    return {
        "existing_bbox_iou_max": float(max_iou),
        "existing_bbox_coverage_ratio": existing_bbox_coverage_ratio,
        "front_occlusion_ratio": front_occlusion_ratio,
        "visible_ratio_estimate": float(max(0.0, 1.0 - front_occlusion_ratio)),
        "front_occluder_count": len(front_boxes),
        "front_occluder_bboxes": front_boxes,
    }


def adapt_occlusion_for_mode(occlusion: dict[str, Any], mode: str) -> dict[str, Any]:
    adapted = dict(occlusion)
    adapted["front_occlusion_ratio_raw"] = float(occlusion["front_occlusion_ratio"])
    adapted["visible_ratio_estimate_raw"] = float(occlusion["visible_ratio_estimate"])
    adapted["front_occluder_count_raw"] = int(occlusion["front_occluder_count"])
    if mode == "ignore":
        adapted["front_occlusion_ratio"] = 0.0
        adapted["visible_ratio_estimate"] = 1.0
        adapted["front_occluder_count"] = 0
        adapted["front_occluder_bboxes"] = []
    return adapted


def evaluate_candidate_visibility(
    candidate: dict[str, Any],
    context: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    box_size = np.asarray(candidate.get("effective_box_size_lwh", candidate["box_size_lwh"]), dtype=np.float64)
    obj_to_world = np.asarray(candidate["obj_to_world"], dtype=np.float64)

    visible = []
    for frame in context["all_frames"]:
        world_to_camera = context["world_to_camera_by_frame"][frame]
        geometry = project_box_geometry(
            obj_to_world,
            box_size,
            world_to_camera,
            context["intrinsic"],
            context["width"],
            context["height"],
        )
        if geometry is None:
            continue
        area = float(geometry["bbox_area"])
        if not (args.min_bbox_area <= area <= args.max_bbox_area):
            continue
        vehicle_mask = context["vehicle_masks_by_frame"].get(frame)
        mask_overlap = 0.0 if vehicle_mask is None else bbox_mask_overlap(vehicle_mask, geometry["bbox"])
        if mask_overlap > args.max_vehicle_mask_overlap:
            continue
        occlusion = analyze_existing_vehicle_occlusion(
            geometry["bbox"],
            float(geometry["depth_min_m"]),
            context["existing_vehicle_projections"].get(frame, []),
            args,
        )
        occlusion = adapt_occlusion_for_mode(occlusion, args.front_occlusion_mode)
        if args.front_occlusion_mode in {"filter", "filter_and_mask"}:
            if occlusion["front_occlusion_ratio"] > float(args.max_front_occlusion_ratio):
                continue
            if occlusion["visible_ratio_estimate"] < float(args.min_visible_bbox_ratio):
                continue
        visible.append(
            {
                "frame": int(frame),
                "area": area,
                "bbox": geometry["bbox"],
                "vehicle_mask_overlap": float(mask_overlap),
                "depth_center_m": float(geometry["depth_center_m"]),
                "depth_min_m": float(geometry["depth_min_m"]),
                "depth_mean_m": float(geometry["depth_mean_m"]),
                "existing_bbox_iou_max": float(occlusion["existing_bbox_iou_max"]),
                "existing_bbox_coverage_ratio": float(occlusion["existing_bbox_coverage_ratio"]),
                "front_occlusion_ratio": float(occlusion["front_occlusion_ratio"]),
                "front_occlusion_ratio_raw": float(occlusion["front_occlusion_ratio_raw"]),
                "visible_ratio_estimate": float(occlusion["visible_ratio_estimate"]),
                "visible_ratio_estimate_raw": float(occlusion["visible_ratio_estimate_raw"]),
                "front_occluder_count": int(occlusion["front_occluder_count"]),
                "front_occluder_count_raw": int(occlusion["front_occluder_count_raw"]),
                "front_occluder_bboxes": occlusion["front_occluder_bboxes"],
            }
        )

    candidate["visible_frames"] = visible
    candidate["num_visible_frames"] = len(visible)
    if not visible:
        candidate["score"] = -1e9
        candidate["visible_ratio_estimate_mean"] = 0.0
        candidate["front_occlusion_ratio_max"] = 1.0
        candidate["existing_bbox_coverage_ratio_max"] = 1.0
        return

    areas = np.asarray([item["area"] for item in visible], dtype=np.float64)
    visible_ratios = np.asarray([item["visible_ratio_estimate"] for item in visible], dtype=np.float64)
    front_occlusions = np.asarray([item["front_occlusion_ratio"] for item in visible], dtype=np.float64)
    bbox_coverages = np.asarray([item["existing_bbox_coverage_ratio"] for item in visible], dtype=np.float64)
    first_visible = int(visible[0]["frame"])
    candidate["visible_ratio_estimate_mean"] = float(visible_ratios.mean())
    candidate["front_occlusion_ratio_max"] = float(front_occlusions.max())
    candidate["existing_bbox_coverage_ratio_max"] = float(bbox_coverages.max())
    candidate["score"] = float(
        len(visible) * 1000.0
        + min(float(candidate["vehicle_clearance_m"]), 10.0) * 100.0
        + min(float(candidate["ego_clearance_m"]), 15.0) * 50.0
        + float(areas.mean()) / 500.0
        + float(visible_ratios.mean()) * 400.0
        - float(front_occlusions.mean()) * 600.0
        - float(bbox_coverages.mean()) * 250.0
        - abs(float(candidate["lateral_offset_m"])) * 20.0
        - first_visible * 10.0
    )


def build_candidate_pool(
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
    world_to_camera_by_frame = load_world_to_camera_by_frame(gs_para_dir, camera_index, all_frames)
    vehicle_records = collect_vehicle_centers(instances)
    road_records = build_road_corridor_records(vehicle_records, origin, forward, right)
    box_size = np.asarray(args.object_size, dtype=np.float64)
    candidate_radius = float(max(box_size[0], box_size[1]) * 0.5)
    vehicle_masks_by_frame: dict[int, np.ndarray | None] = {}
    for frame in all_frames:
        mask_path = gs_para_dir / "dynamic_masks" / "vehicle" / f"{frame:03d}_{camera_index}.png"
        vehicle_masks_by_frame[frame] = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    visibility_context = {
        "all_frames": all_frames,
        "intrinsic": intrinsic,
        "width": width,
        "height": height,
        "world_to_camera_by_frame": world_to_camera_by_frame,
        "vehicle_masks_by_frame": vehicle_masks_by_frame,
    }
    visibility_context["existing_vehicle_projections"] = build_existing_vehicle_projection_index(
        instances,
        world_to_camera_by_frame,
        intrinsic,
        width,
        height,
    )
    start, end, step = args.forward_range

    candidates = []
    for forward_distance in np.arange(start, end + 1e-6, step):
        for lateral in args.lateral_offsets:
            center = origin + forward * forward_distance + right * lateral
            center = center.astype(np.float64)
            center[2] = box_size[2] * 0.5
            ego_clearance, vehicle_clearance, nearest_vehicle = compute_candidate_clearances(
                center,
                candidate_radius,
                ego_centers,
                vehicle_records,
            )
            if ego_clearance < args.min_ego_clearance:
                continue
            if vehicle_clearance < args.min_vehicle_clearance:
                continue
            road_corridor = infer_local_road_corridor(float(forward_distance), road_records, args)

            obj_to_world = make_transform(center, road_yaw)
            candidate = {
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
                "obj_to_world": obj_to_world.tolist(),
                "box_size_lwh": box_size.tolist(),
                "insert_radius_m": candidate_radius,
                "road_corridor": road_corridor,
            }
            evaluate_candidate_visibility(candidate, visibility_context, args)
            if not candidate["visible_frames"]:
                continue
            candidates.append(candidate)
    if not candidates:
        raise RuntimeError("No valid insertion candidate found.")
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return {
        "candidates": candidates,
        "evaluation_context": {
            "all_frames": visibility_context["all_frames"],
            "intrinsic": visibility_context["intrinsic"],
            "width": visibility_context["width"],
            "height": visibility_context["height"],
            "world_to_camera_by_frame": visibility_context["world_to_camera_by_frame"],
            "vehicle_masks_by_frame": visibility_context["vehicle_masks_by_frame"],
            "existing_vehicle_projections": visibility_context["existing_vehicle_projections"],
            "ego_centers": ego_centers,
            "vehicle_records": vehicle_records,
        },
        "camera_origin_world": origin.tolist(),
        "camera_forward_world_xy": forward.tolist(),
        "camera_right_world_xy": right.tolist(),
    }


def insertion_clearance(candidate: dict[str, Any], selected: list[dict[str, Any]]) -> float:
    center = np.asarray(candidate["center_world"], dtype=np.float64)
    radius = float(candidate["insert_radius_m"])
    if not selected:
        return 1e9
    clearances = []
    for item in selected:
        other = np.asarray(item["center_world"], dtype=np.float64)
        other_radius = float(item["insert_radius_m"])
        clearances.append(float(np.linalg.norm(center[:2] - other[:2]) - radius - other_radius))
    return min(clearances)


def bbox_iou(a: list[float], b: list[float]) -> float:
    inter = bbox_intersection_area(a, b)
    area_a = bbox_area_2d(a)
    area_b = bbox_area_2d(b)
    return float(inter / max(area_a + area_b - inter, 1e-9))


def max_insert_bbox_iou(candidate: dict[str, Any], selected: list[dict[str, Any]]) -> float:
    if not selected:
        return 0.0
    candidate_by_frame = {int(item["frame"]): item["bbox"] for item in candidate["visible_frames"]}
    max_iou = 0.0
    for selected_item in selected:
        for visible in selected_item["visible_frames"]:
            frame = int(visible["frame"])
            if frame not in candidate_by_frame:
                continue
            max_iou = max(max_iou, bbox_iou(candidate_by_frame[frame], visible["bbox"]))
    return float(max_iou)


def select_multiple_candidates(
    gs_para_dir: Path,
    camera_index: int,
    instances: dict[str, Any],
    assets: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    pool = build_candidate_pool(gs_para_dir, camera_index, instances, args)
    candidates = pool["candidates"]
    evaluation_context = pool["evaluation_context"]
    max_attempts = max(int(args.placement_attempts), 1)
    target_insertions = max(1, int(args.num_insertions))
    minimum_required = max(1, min(int(args.min_successful_insertions), target_insertions))
    require_exact_assets = bool(args.asset_ids)
    best_partial: list[dict[str, Any]] = []
    evaluated_cache: dict[tuple[str, int], dict[str, Any] | None] = {}
    for attempt in range(max_attempts):
        selected = []
        rng = random.Random(args.seed + attempt * 9973)
        failed = False
        asset_sequence = [copy.deepcopy(asset) for asset in assets]
        if not require_exact_assets:
            rng.shuffle(asset_sequence)
        for asset in asset_sequence:
            if len(selected) >= target_insertions:
                break
            valid = []
            asset_id = asset["asset_id"]
            for candidate_index, candidate in enumerate(candidates):
                cache_key = (asset_id, candidate_index)
                if cache_key not in evaluated_cache:
                    candidate_item = copy.deepcopy(candidate)
                    candidate_item["asset"] = copy.deepcopy(asset)
                    apply_effective_box_size(candidate_item)
                    candidate_radius = float(candidate_item["insert_radius_m"])
                    center = np.asarray(candidate_item["center_world"], dtype=np.float64)
                    ego_clearance, vehicle_clearance, nearest_vehicle = compute_candidate_clearances(
                        center,
                        candidate_radius,
                        evaluation_context["ego_centers"],
                        evaluation_context["vehicle_records"],
                    )
                    candidate_item["ego_clearance_m"] = float(ego_clearance)
                    candidate_item["vehicle_clearance_m"] = float(vehicle_clearance)
                    candidate_item["nearest_vehicle"] = None
                    if nearest_vehicle is not None:
                        candidate_item["nearest_vehicle"] = {
                            "instance_index": nearest_vehicle["instance_index"],
                            "frame": nearest_vehicle["frame"],
                            "class_name": nearest_vehicle["class_name"],
                        }
                    evaluate_candidate_visibility(candidate_item, evaluation_context, args)
                    evaluated_cache[cache_key] = candidate_item if candidate_item["visible_frames"] else None
                cached_candidate = evaluated_cache[cache_key]
                if cached_candidate is None:
                    continue
                candidate_item = copy.deepcopy(cached_candidate)
                if candidate_item["ego_clearance_m"] < args.min_ego_clearance:
                    continue
                if candidate_item["vehicle_clearance_m"] < args.min_vehicle_clearance:
                    continue
                road_clearance = road_corridor_clearance(candidate_item, args)
                if road_clearance < -float(args.road_boundary_tolerance):
                    continue
                clearance = insertion_clearance(candidate_item, selected)
                if clearance < args.min_insert_clearance:
                    continue
                bbox_overlap = max_insert_bbox_iou(candidate_item, selected)
                if bbox_overlap > args.max_insert_bbox_iou:
                    continue
                valid.append((candidate_item, clearance, bbox_overlap, road_clearance))
            if not valid:
                if require_exact_assets:
                    failed = True
                    break
                continue
            valid.sort(key=lambda item: item[0]["score"], reverse=True)
            if args.placement_policy == "random_top_k" and attempt < max_attempts - 1:
                top_k = max(1, min(int(args.candidate_random_top_k), len(valid)))
                best, best_clearance, best_bbox_overlap, best_road_clearance = rng.choice(valid[:top_k])
            else:
                best, best_clearance, best_bbox_overlap, best_road_clearance = valid[0]
            best["insertion_index"] = len(selected)
            best["insert_clearance_m"] = None if best_clearance is None or best_clearance > 1e8 else float(best_clearance)
            best["insert_bbox_iou_max"] = float(best_bbox_overlap)
            best["road_corridor_clearance_m"] = None if best_road_clearance > 1e8 else float(best_road_clearance)
            selected.append(best)
        if len(selected) > len(best_partial):
            best_partial = [copy.deepcopy(item) for item in selected]
        if not failed and len(selected) >= target_insertions:
            return {
                "selected": selected,
                "top_candidates": candidates[:100],
                "camera_origin_world": pool["camera_origin_world"],
                "camera_forward_world_xy": pool["camera_forward_world_xy"],
                "camera_right_world_xy": pool["camera_right_world_xy"],
            }
    if len(best_partial) >= minimum_required:
        return {
            "selected": best_partial,
            "top_candidates": candidates[:100],
            "camera_origin_world": pool["camera_origin_world"],
            "camera_forward_world_xy": pool["camera_forward_world_xy"],
            "camera_right_world_xy": pool["camera_right_world_xy"],
            "selection_warning": (
                f"Only placed {len(best_partial)} insertions out of requested {target_insertions} "
                f"after {max_attempts} placement attempts."
            ),
        }
    raise RuntimeError(
        f"Only selected {len(best_partial)} insertions after {max_attempts} placement attempts; "
        f"minimum required is {minimum_required} with min_insert_clearance={args.min_insert_clearance}"
    )


def draw_topdown_multi(out_path: Path, selection: dict[str, Any], gs_para_dir: Path, instances: dict[str, Any]) -> None:
    selected = selection["selected"]
    lidar_poses = load_lidar_poses(gs_para_dir)
    ego = np.asarray([pose[:3, 3] for _, pose in lidar_poses], dtype=np.float64)
    vehicle_records = collect_vehicle_centers(instances)
    centers = [np.asarray(item["center_world"], dtype=np.float64) for item in selected]
    pts = [ego[:, :2]] + [center[None, :2] for center in centers]
    for record in vehicle_records:
        if any(np.linalg.norm(record["center"][:2] - center[:2]) < 45.0 for center in centers):
            pts.append(record["center"][None, :2])
    all_xy = np.concatenate(pts, axis=0)
    min_xy = all_xy.min(axis=0) - 20.0
    max_xy = all_xy.max(axis=0) + 20.0
    scale = 5.0
    width = int(max(700, (max_xy[0] - min_xy[0]) * scale))
    height = int(max(460, (max_xy[1] - min_xy[1]) * scale))
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)

    def xy_to_px(xy: np.ndarray) -> tuple[int, int]:
        x = int((xy[0] - min_xy[0]) * scale)
        y = int(height - 1 - (xy[1] - min_xy[1]) * scale)
        return x, y

    for a, b in zip(ego[:-1], ego[1:]):
        cv2.line(canvas, xy_to_px(a[:2]), xy_to_px(b[:2]), (80, 80, 80), 2, cv2.LINE_AA)
    for record in vehicle_records:
        xy = record["center"][:2]
        if any(np.linalg.norm(xy - center[:2]) < 45.0 for center in centers):
            cv2.circle(canvas, xy_to_px(xy), 3, (180, 180, 180), -1, cv2.LINE_AA)
    for index, item in enumerate(selected):
        center = np.asarray(item["center_world"], dtype=np.float64)
        color = COLORS[index % len(COLORS)]
        cv2.circle(canvas, xy_to_px(center[:2]), 9, color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{index}:{item['asset']['asset_id']}",
            (xy_to_px(center[:2])[0] + 8, xy_to_px(center[:2])[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.putText(canvas, "ego trajectory", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 80), 2, cv2.LINE_AA)
    cv2.putText(canvas, "inserted vehicles", (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 120, 220), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)


class MultiGaussianModel(nn.Module):
    def __init__(self, scene_model: Any | None, asset_specs: list[dict[str, Any]]) -> None:
        super().__init__()
        if scene_model is None and not asset_specs:
            raise ValueError("At least one scene or asset model is required.")
        base_model = scene_model if scene_model is not None else asset_specs[0]["asset_model"]
        self.max_sh_degree = base_model.max_sh_degree
        self.active_sh_degree = base_model.active_sh_degree
        self.spatial_lr_scale = 0.0
        self.has_scene = scene_model is not None
        self.num_assets = len(asset_specs)

        if scene_model is not None:
            self.register_buffer("scene_xyz", scene_model._xyz.detach().clone())
            self.register_buffer("scene_features_dc", scene_model._features_dc.detach().clone())
            self.register_buffer("scene_features_rest", scene_model._features_rest.detach().clone())
            self.register_buffer("scene_opacity_raw", scene_model._opacity.detach().clone())
            self.register_buffer("scene_scaling_raw", scene_model._scaling.detach().clone())
            self.register_buffer("scene_rotation_raw", F.normalize(scene_model._rotation.detach().clone(), dim=1))

        for index, spec in enumerate(asset_specs):
            asset_model = spec["asset_model"]
            asset_xyz = asset_model._xyz.detach().clone()
            mins = asset_xyz.min(dim=0).values
            maxs = asset_xyz.max(dim=0).values
            center = (mins + maxs) * 0.5
            scale = float(spec["asset_scale"])
            gaussian_scale = float(spec.get("asset_gaussian_scale", scale))
            scaling_raw, fallback_radius, used_fallback = scaled_asset_scaling_raw(asset_model, gaussian_scale)
            rotation = np.asarray(spec["asset_rotation"], dtype=np.float64)
            translation = np.asarray(spec["asset_translation"], dtype=np.float64)
            q = matrix_to_quat_wxyz(rotation)
            features_dc = asset_model._features_dc.detach().clone()
            features_rest = asset_model._features_rest.detach().clone()
            features_dc, features_rest = apply_asset_color_adjustment_to_sh(
                features_dc,
                features_rest,
                spec.get("asset_color_adjustment"),
                spec.get("asset_palette_tuning"),
            )

            self.register_buffer(f"asset_{index}_xyz_centered", asset_xyz - center)
            self.register_buffer(f"asset_{index}_features_dc", features_dc)
            self.register_buffer(f"asset_{index}_features_rest", features_rest)
            self.register_buffer(f"asset_{index}_opacity_raw", asset_model._opacity.detach().clone())
            self.register_buffer(f"asset_{index}_scaling_raw", scaling_raw)
            self.register_buffer(f"asset_{index}_rotation_raw", F.normalize(asset_model._rotation.detach().clone(), dim=1))
            self.register_buffer(f"asset_{index}_rotation", torch.tensor(rotation, dtype=torch.float32, device="cuda"))
            self.register_buffer(f"asset_{index}_translation", torch.tensor(translation, dtype=torch.float32, device="cuda"))
            self.register_buffer(f"asset_{index}_rotation_quat", torch.tensor(q, dtype=torch.float32, device="cuda").view(1, 4))
            setattr(self, f"asset_{index}_scale", scale)
            setattr(self, f"asset_{index}_gaussian_scale", gaussian_scale)
            setattr(self, f"asset_{index}_gaussian_base_radius", fallback_radius)
            setattr(self, f"asset_{index}_gaussian_scale_fallback_used", used_fallback)

    @property
    def get_xyz(self) -> torch.Tensor:
        parts = []
        if self.has_scene:
            parts.append(self.scene_xyz)
        for index in range(self.num_assets):
            xyz = getattr(self, f"asset_{index}_xyz_centered") * getattr(self, f"asset_{index}_scale")
            rotation = getattr(self, f"asset_{index}_rotation")
            translation = getattr(self, f"asset_{index}_translation")
            parts.append(xyz @ rotation.transpose(0, 1) + translation)
        return torch.cat(parts, dim=0)

    @property
    def get_features(self) -> torch.Tensor:
        parts = []
        if self.has_scene:
            parts.append(torch.cat((self.scene_features_dc, self.scene_features_rest), dim=1))
        for index in range(self.num_assets):
            parts.append(torch.cat((getattr(self, f"asset_{index}_features_dc"), getattr(self, f"asset_{index}_features_rest")), dim=1))
        return torch.cat(parts, dim=0)

    @property
    def get_opacity(self) -> torch.Tensor:
        parts = []
        if self.has_scene:
            parts.append(self.scene_opacity_raw)
        for index in range(self.num_assets):
            parts.append(getattr(self, f"asset_{index}_opacity_raw"))
        return torch.sigmoid(torch.cat(parts, dim=0))

    @property
    def get_scaling(self) -> torch.Tensor:
        parts = []
        if self.has_scene:
            parts.append(self.scene_scaling_raw)
        for index in range(self.num_assets):
            parts.append(getattr(self, f"asset_{index}_scaling_raw"))
        return torch.exp(torch.cat(parts, dim=0))

    @property
    def get_rotation(self) -> torch.Tensor:
        parts = []
        if self.has_scene:
            parts.append(self.scene_rotation_raw)
        for index in range(self.num_assets):
            raw = getattr(self, f"asset_{index}_rotation_raw")
            quat = getattr(self, f"asset_{index}_rotation_quat").expand(raw.shape[0], 4)
            parts.append(quat_mul_wxyz(quat, raw))
        return F.normalize(torch.cat(parts, dim=0), dim=1)


def select_render_frames(gs_para_dir: Path, camera_index: int, selected: list[dict[str, Any]], max_visible_frames: int, mode: str) -> list[int]:
    counter = Counter()
    for item in selected:
        for visible in item["visible_frames"]:
            counter[int(visible["frame"])] += 1
    visible_frames = sorted(counter)
    if mode == "visible_union":
        frames = visible_frames
    elif mode == "span":
        if not visible_frames:
            frames = []
        else:
            image_frames = {
                int(path.stem.split("_")[0])
                for path in (gs_para_dir / "images").glob(f"*_{camera_index}.jpg")
            }
            frames = [frame for frame in range(visible_frames[0], visible_frames[-1] + 1) if frame in image_frames]
    elif mode == "all_frames":
        frames = sorted(
            int(path.stem.split("_")[0])
            for path in (gs_para_dir / "images").glob(f"*_{camera_index}.jpg")
        )
    else:
        raise ValueError(f"Unsupported render frame mode: {mode}")
    if max_visible_frames > 0:
        frames = frames[:max_visible_frames]
    return frames


def load_render_assets(args: argparse.Namespace, selected: list[dict[str, Any]]) -> tuple[dict[str, Any], int]:
    add_gaussian_splatting_to_path(args.gs_dir.expanduser().resolve())
    from gaussian_renderer import GaussianModel

    loaded: dict[str, Any] = {}
    sh_degree = None
    for item in selected:
        asset = item["asset"]
        asset_id = asset["asset_id"]
        if asset_id in loaded:
            item["asset_extent_xyz_before_scale"] = loaded[asset_id]["extent"].tolist()
            item["asset_gaussian_base_radius_before_scale"] = loaded[asset_id]["gaussian_base_radius"]
            item["asset_gaussian_scale_fallback_required"] = loaded[asset_id]["gaussian_scale_fallback_required"]
            set_render_asset_scale(item, loaded[asset_id]["extent"])
            continue
        asset_ply = Path(asset["mesh2splat_ply"]).expanduser().resolve()
        asset_degree = infer_sh_degree(asset_ply)
        if sh_degree is None:
            sh_degree = asset_degree
        elif asset_degree != sh_degree:
            raise ValueError(f"SH degree mismatch among assets: {asset_id} has {asset_degree}, expected {sh_degree}")
        model = GaussianModel(asset_degree)
        model.load_ply(str(asset_ply))
        extent = (model._xyz.detach().max(dim=0).values - model._xyz.detach().min(dim=0).values).cpu().numpy()
        scaling_raw = model._scaling.detach()
        scale_fallback_required = bool((~(torch.isfinite(scaling_raw) & (scaling_raw > -80.0))).any().item())
        gaussian_base_radius = estimate_gaussian_base_radius(model._xyz.detach())
        loaded[asset_id] = {
            "model": model,
            "extent": extent,
            "ply": asset_ply,
            "gaussian_base_radius": gaussian_base_radius,
            "gaussian_scale_fallback_required": scale_fallback_required,
        }
        item["asset_extent_xyz_before_scale"] = extent.tolist()
        item["asset_gaussian_base_radius_before_scale"] = gaussian_base_radius
        item["asset_gaussian_scale_fallback_required"] = scale_fallback_required
        set_render_asset_scale(item, extent)
    if sh_degree is None:
        raise RuntimeError("No asset was loaded.")
    return loaded, int(sh_degree)


def render_asset_rgba(
    render_fn: Any,
    camera: Any,
    pipe: SimpleNamespace,
    bg_black: torch.Tensor,
    bg_white: torch.Tensor,
    asset_spec: dict[str, Any],
    scale_modifier: float,
) -> tuple[np.ndarray, np.ndarray]:
    asset_model = MultiGaussianModel(None, [asset_spec])
    asset_black = render_fn(camera, asset_model, pipe, bg_black, scaling_modifier=scale_modifier)["render"]
    torch.cuda.synchronize()
    asset_white = render_fn(camera, asset_model, pipe, bg_white, scaling_modifier=scale_modifier)["render"]
    torch.cuda.synchronize()

    asset_black_rgb = asset_black.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    asset_white_rgb = asset_white.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    alpha = 1.0 - np.mean(asset_white_rgb - asset_black_rgb, axis=2, keepdims=True)
    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    asset_rgb = np.divide(
        asset_black_rgb,
        np.maximum(alpha, 1e-4),
        out=np.zeros_like(asset_black_rgb),
        where=alpha > 1e-4,
    ).astype(np.float32)

    del asset_model, asset_black, asset_white
    return asset_rgb, alpha


def mask_alpha_with_occluders(
    alpha: np.ndarray,
    occluder_bboxes: list[list[float]],
    resolution_scale: float,
    padding_px: int,
) -> np.ndarray:
    if not occluder_bboxes:
        return alpha
    masked = alpha.copy()
    height, width = masked.shape[:2]
    padding = max(int(padding_px), 0)
    for bbox in occluder_bboxes:
        x1 = int(math.floor(float(bbox[0]) * resolution_scale)) - padding
        y1 = int(math.floor(float(bbox[1]) * resolution_scale)) - padding
        x2 = int(math.ceil(float(bbox[2]) * resolution_scale)) + padding
        y2 = int(math.ceil(float(bbox[3]) * resolution_scale)) + padding
        xa, ya = max(0, x1), max(0, y1)
        xb, yb = min(width, x2), min(height, y2)
        if xb <= xa or yb <= ya:
            continue
        masked[ya:yb, xa:xb, :] = 0.0
    return masked


def camera_name_from_index(camera_index: int) -> str:
    return next((name for name, idx in CAMERA_NAME_TO_INDEX.items() if idx == camera_index), str(camera_index))


def resolve_original_vehicle_mask_index(args: argparse.Namespace, out_dir: Path, camera_name: str) -> Path | None:
    if args.original_vehicle_mask_index is not None:
        return args.original_vehicle_mask_index.expanduser().resolve()
    candidates: list[Path] = []
    if args.original_vehicle_mask_root is not None:
        root = args.original_vehicle_mask_root.expanduser().resolve()
        candidates.extend(
            [
                root / camera_name / "index.json",
                root / "associated_vehicle_masks" / camera_name / "index.json",
                root / "index.json",
            ]
        )
    candidates.append(out_dir / "associated_vehicle_masks" / "index.json")
    for path in candidates:
        if path.exists():
            return path.resolve()
    return None


def load_original_vehicle_mask_observations(index_path: Path) -> dict[int, list[dict[str, Any]]]:
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    index_dir = index_path.parent
    frames = index_data.get("frames", {})
    observations_by_frame: dict[int, list[dict[str, Any]]] = {}
    for frame_raw, observations in frames.items():
        frame = int(frame_raw)
        frame_observations = []
        for obs in observations:
            item = dict(obs)
            mask_path = Path(str(item["mask_path"])).expanduser()
            if not mask_path.is_absolute():
                mask_path = index_dir / mask_path
            item["mask_path"] = str(mask_path.resolve())
            frame_observations.append(item)
        observations_by_frame[frame] = frame_observations
    return observations_by_frame


def scaled_bbox(bbox: list[float], scale: float) -> list[float]:
    return [float(v) * float(scale) for v in bbox]


def read_scaled_mask(mask_path: Path, height: int, width: int) -> np.ndarray | None:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def mask_alpha_with_original_vehicle_masks(
    alpha: np.ndarray,
    candidate_bbox_scaled: list[float],
    candidate_depth_m: float,
    observations: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not observations:
        return alpha, {
            "sam_mask_front_occlusion_ratio": 0.0,
            "sam_mask_front_occluder_count": 0,
            "sam_mask_front_occluders": [],
        }

    height, width = alpha.shape[:2]
    active_alpha = alpha[..., 0] > float(args.original_vehicle_mask_alpha_threshold)
    if not np.any(active_alpha):
        return alpha, {
            "sam_mask_front_occlusion_ratio": 0.0,
            "sam_mask_front_occluder_count": 0,
            "sam_mask_front_occluders": [],
        }

    padding = max(int(args.front_occluder_padding_px), 0)
    kernel = None
    if padding > 0:
        kernel = np.ones((2 * padding + 1, 2 * padding + 1), dtype=np.uint8)

    front_mask = np.zeros((height, width), dtype=bool)
    front_occluders = []
    for obs in observations:
        obs_depth = float(obs.get("depth_min_m", obs.get("depth_center_m", 1e9)))
        if obs_depth + float(args.front_depth_margin_m) >= float(candidate_depth_m):
            continue
        obs_bbox = obs.get("mask_bbox") or obs.get("projected_bbox")
        if obs_bbox is not None:
            obs_bbox_scaled = scaled_bbox([float(v) for v in obs_bbox], args.resolution_scale)
            if bbox_intersection_area(candidate_bbox_scaled, obs_bbox_scaled) <= 0.0:
                continue
        mask = read_scaled_mask(Path(str(obs["mask_path"])), height, width)
        if mask is None:
            continue
        if kernel is not None:
            mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
        overlap = mask & active_alpha
        if not np.any(overlap):
            continue
        front_mask |= mask
        front_occluders.append(
            {
                "instance_token": obs.get("instance_token"),
                "gs_instance_index": obs.get("gs_instance_index"),
                "class_name": obs.get("class_name"),
                "depth_min_m": obs_depth,
                "mask_area_px": int(obs.get("mask_area_px", int(mask.sum()))),
                "match_score": float(obs.get("match_score", 0.0)),
            }
        )

    if not front_occluders:
        return alpha, {
            "sam_mask_front_occlusion_ratio": 0.0,
            "sam_mask_front_occluder_count": 0,
            "sam_mask_front_occluders": [],
        }

    alpha_sum = float(alpha.sum())
    masked = alpha.copy()
    masked[front_mask, :] = 0.0
    visible_ratio = float(masked.sum() / max(alpha_sum, 1e-6))
    return masked, {
        "sam_mask_front_occlusion_ratio": float(max(0.0, 1.0 - visible_ratio)),
        "sam_mask_front_occluder_count": len(front_occluders),
        "sam_mask_front_occluders": front_occluders,
    }


def compose_layers_on_background(background_rgb: np.ndarray, layers: list[dict[str, Any]]) -> np.ndarray:
    out = background_rgb.astype(np.float32).copy()
    for layer in sorted(layers, key=lambda item: (float(item["depth_min_m"]), int(item["insertion_index"])), reverse=True):
        alpha = layer["alpha"]
        out = layer["asset_rgb"] * alpha + out * (1.0 - alpha)
    return out


def compose_layers_on_black(shape: tuple[int, int, int], layers: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.zeros(shape, dtype=np.float32)
    alpha = np.zeros(shape[:2] + (1,), dtype=np.float32)
    for layer in sorted(layers, key=lambda item: (float(item["depth_min_m"]), int(item["insertion_index"])), reverse=True):
        layer_alpha = layer["alpha"]
        rgb = layer["asset_rgb"] * layer_alpha + rgb * (1.0 - layer_alpha)
        alpha = layer_alpha + alpha * (1.0 - layer_alpha)
    return rgb, alpha


def render_sequence(args: argparse.Namespace, selection: dict[str, Any], instances: dict[str, Any]) -> dict[str, Any]:
    gs_para_dir = args.gs_para_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    camera_index = CAMERA_NAME_TO_INDEX.get(args.camera, None)
    if camera_index is None:
        camera_index = int(args.camera)
    camera_name = camera_name_from_index(camera_index)
    profile = args.frame_export_profile
    if args.apply_affine and profile not in {"full", "insert_render_only"}:
        raise ValueError(
            "Scene affine outputs currently require --frame-export-profile full or insert_render_only."
        )

    need_insert_render = profile in {"full", "insert_render_only"}
    need_scene_only = profile == "full"
    need_composite = profile in {"full", "composite_only", "composite_with_asset_layers"}
    need_asset_only = profile in {"full", "composite_with_asset_layers", "vehicle_layer_affine_prep"}
    need_asset_alpha = profile in {"full", "composite_with_asset_layers", "vehicle_layer_affine_prep"}
    need_original_bbox = profile == "full"
    need_composite_bbox = profile == "full"
    need_comparison = profile == "full"
    need_scene_model = need_insert_render or need_scene_only or need_comparison
    need_separate_scene_render = need_scene_only or need_comparison or (
        need_insert_render and args.insert_render_mode == "layer_composite"
    )
    need_original_rgb = need_composite or need_composite_bbox or need_comparison
    need_asset_layer_export = need_asset_only or need_asset_alpha
    need_layer_rgba = need_asset_layer_export or need_composite or need_composite_bbox or need_comparison
    original_vehicle_mask_index = None
    original_vehicle_masks_by_frame: dict[int, list[dict[str, Any]]] = {}
    if args.original_vehicle_occlusion_mode == "sam_mask":
        original_vehicle_mask_index = resolve_original_vehicle_mask_index(args, out_dir, camera_name)
        if original_vehicle_mask_index is None:
            raise FileNotFoundError(
                "SAM original-vehicle occlusion was requested, but no mask index was found. "
                "Pass --original-vehicle-mask-root or --original-vehicle-mask-index."
            )
        original_vehicle_masks_by_frame = load_original_vehicle_mask_observations(original_vehicle_mask_index)
    if need_insert_render and args.skip_scene:
        raise ValueError("insert_render output requires scene rendering; remove --skip-scene or change frame export profile.")
    if need_insert_render and args.insert_render_mode == "joint_scene_render" and args.front_occlusion_mode != "ignore":
        raise ValueError(
            "joint_scene_render currently requires --front-occlusion-mode ignore so rendered images stay aligned "
            "with exported bbox annotations."
        )

    local_from_world, coordinate_assumption = coordinate_transform(gs_para_dir, args.scene_coordinate)
    intrinsic_full = load_intrinsic(gs_para_dir, camera_index)
    asset_offset_rotation = rotation_offsets(
        args.asset_yaw_offset_deg,
        args.asset_pitch_offset_deg,
        args.asset_roll_offset_deg,
    )
    selected = selection["selected"]
    visible_frames = select_render_frames(gs_para_dir, camera_index, selected, args.max_visible_frames, args.render_frame_mode)
    if not visible_frames:
        raise RuntimeError(f"No render frames selected for camera={camera_index}")
    reference_image = cv2.imread(str(gs_para_dir / "images" / f"{visible_frames[0]:03d}_{camera_index}.jpg"), cv2.IMREAD_COLOR)
    if reference_image is None:
        raise FileNotFoundError(gs_para_dir / "images" / f"{visible_frames[0]:03d}_{camera_index}.jpg")
    ref_height, ref_width = reference_image.shape[:2]
    world_to_camera_by_frame = load_world_to_camera_by_frame(gs_para_dir, camera_index, visible_frames)
    existing_vehicle_projections = build_existing_vehicle_projection_index(
        instances,
        world_to_camera_by_frame,
        intrinsic_full,
        ref_width,
        ref_height,
    )

    add_gaussian_splatting_to_path(args.gs_dir.expanduser().resolve())
    from gaussian_renderer import GaussianModel, render

    loaded_assets, asset_sh_degree = load_render_assets(args, selected)
    asset_color_adjustment = asset_color_adjustment_from_args(args)
    asset_color_tuning_config = load_asset_color_tuning_config(args.asset_color_tuning_config)
    scene_model = None
    if not args.skip_scene:
        scene_ply = args.scene_ply.expanduser().resolve()
        scene_sh_degree = infer_sh_degree(scene_ply)
        if scene_sh_degree != asset_sh_degree:
            raise ValueError(f"SH degree mismatch: scene={scene_sh_degree}, asset={asset_sh_degree}")
        scene_model = GaussianModel(scene_sh_degree)
        scene_model.load_ply(str(scene_ply))
    if need_scene_model and scene_model is None:
        raise RuntimeError("Selected frame export profile requires scene rendering, but scene_model is disabled.")

    asset_specs_by_insertion_index: dict[int, dict[str, Any]] = {}
    for insertion_index, item in enumerate(selected):
        asset_to_world = np.asarray(item["obj_to_world"], dtype=np.float64)
        asset_to_local = local_from_world @ asset_to_world
        asset_rotation = asset_to_local[:3, :3] @ asset_offset_rotation
        asset_translation = asset_to_local[:3, 3]
        asset_id = item["asset"]["asset_id"]
        asset_specs_by_insertion_index[insertion_index] = {
            "asset_model": loaded_assets[asset_id]["model"],
            "asset_rotation": asset_rotation,
            "asset_translation": asset_translation,
            "asset_scale": item["asset_scale"],
            "asset_gaussian_scale": item["asset_gaussian_scale"],
            "asset_color_adjustment": asset_color_adjustment,
            "asset_palette_tuning": asset_palette_tuning_for_asset(asset_color_tuning_config, asset_id),
        }

    joint_scene_model = None
    if need_insert_render and args.insert_render_mode == "joint_scene_render":
        ordered_specs = [asset_specs_by_insertion_index[index] for index in range(len(selected))]
        joint_scene_model = MultiGaussianModel(scene_model, ordered_specs)

    frame_dirs: dict[str, Path] = {}
    if need_original_bbox:
        frame_dirs["original_bbox"] = out_dir / "frames/original_bbox"
    if need_asset_only:
        frame_dirs["asset_only"] = out_dir / "frames/asset_only"
    if need_asset_alpha:
        frame_dirs["asset_alpha"] = out_dir / "frames/asset_alpha"
    if need_composite:
        composite_dir_name = (
            "original_with_inserted_asset_sam_occluded"
            if args.original_vehicle_occlusion_mode == "sam_mask"
            else "original_with_inserted_asset"
        )
        frame_dirs["composite"] = out_dir / "frames" / composite_dir_name
    if need_composite_bbox:
        composite_bbox_dir_name = (
            "original_with_inserted_asset_sam_occluded_bbox"
            if args.original_vehicle_occlusion_mode == "sam_mask"
            else "original_with_inserted_asset_bbox"
        )
        frame_dirs["composite_bbox"] = out_dir / "frames" / composite_bbox_dir_name
    if need_comparison:
        frame_dirs["comparison"] = out_dir / "frames/comparison"
    if need_scene_only:
        frame_dirs["scene_only"] = out_dir / "frames/scene_only"
    if need_insert_render:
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

        width = int(round(full_width * args.resolution_scale))
        height = int(round(full_height * args.resolution_scale))
        intrinsic = intrinsic_full.copy()
        intrinsic[0, :] *= args.resolution_scale
        intrinsic[1, :] *= args.resolution_scale
        if args.resolution_scale != 1.0:
            original = cv2.resize(original_full, (width, height), interpolation=cv2.INTER_AREA)
        else:
            original = original_full

        c2w_local = local_from_world @ c2w_world
        world_to_camera_local = np.linalg.inv(c2w_local)
        camera = make_render_camera(world_to_camera_local, width, height, intrinsic)

        layers = []
        bboxes = []
        hidden_insertions = []
        original_vehicle_mask_observations = original_vehicle_masks_by_frame.get(frame, [])
        for insertion_index, item in enumerate(selected):
            asset_to_world = np.asarray(item["obj_to_world"], dtype=np.float64)
            box_size = np.asarray(item.get("effective_box_size_lwh", item["box_size_lwh"]), dtype=np.float64)
            geometry = project_box_geometry(
                asset_to_world,
                box_size,
                world_to_camera_world,
                intrinsic_full,
                full_width,
                full_height,
            )
            if geometry is None:
                hidden_insertions.append(
                    {
                        "insertion_index": insertion_index,
                        "asset_id": item["asset"]["asset_id"],
                        "hidden_reason": "out_of_view",
                    }
                )
                continue
            occlusion = analyze_existing_vehicle_occlusion(
                geometry["bbox"],
                float(geometry["depth_min_m"]),
                existing_vehicle_projections.get(frame, []),
                args,
            )
            occlusion = adapt_occlusion_for_mode(occlusion, args.front_occlusion_mode)
            bbox_scaled = [float(v) * args.resolution_scale for v in geometry["bbox"]]
            bbox_record = {
                "insertion_index": insertion_index,
                "asset_id": item["asset"]["asset_id"],
                "bbox_2d": geometry["bbox"],
                "bbox_2d_scaled": bbox_scaled,
                "bbox_area": float(geometry["bbox_area"]),
                "bbox_visible_area_estimate": float(geometry["bbox_area"]) * float(occlusion["visible_ratio_estimate"]),
                "depth_center_m": float(geometry["depth_center_m"]),
                "depth_min_m": float(geometry["depth_min_m"]),
                "existing_bbox_iou_max": float(occlusion["existing_bbox_iou_max"]),
                "existing_bbox_coverage_ratio": float(occlusion["existing_bbox_coverage_ratio"]),
                "front_occlusion_ratio": float(occlusion["front_occlusion_ratio"]),
                "front_occlusion_ratio_raw": float(occlusion["front_occlusion_ratio_raw"]),
                "visible_ratio_estimate": float(occlusion["visible_ratio_estimate"]),
                "visible_ratio_estimate_raw": float(occlusion["visible_ratio_estimate_raw"]),
                "front_occluder_count": int(occlusion["front_occluder_count"]),
                "front_occluder_count_raw": int(occlusion["front_occluder_count_raw"]),
                "sam_mask_front_occlusion_ratio": 0.0,
                "sam_mask_front_occluder_count": 0,
                "sam_mask_front_occluders": [],
            }
            if args.front_occlusion_mode in {"filter", "filter_and_mask"} and (
                occlusion["front_occlusion_ratio"] > float(args.max_front_occlusion_ratio)
                or occlusion["visible_ratio_estimate"] < float(args.min_visible_bbox_ratio)
            ):
                bbox_record["hidden_reason"] = "occluded_by_existing_vehicle"
                hidden_insertions.append(bbox_record)
                continue
            if need_layer_rgba:
                asset_spec = asset_specs_by_insertion_index[insertion_index]
                asset_rgb, alpha = render_asset_rgba(
                    render,
                    camera,
                    pipe,
                    bg_black,
                    bg_white,
                    asset_spec,
                    args.scale_modifier,
                )
                masked_alpha = alpha
                if args.front_occlusion_mode == "filter_and_mask":
                    masked_alpha = mask_alpha_with_occluders(
                        alpha,
                        occlusion["front_occluder_bboxes"],
                        args.resolution_scale,
                        args.front_occluder_padding_px,
                    )
                if args.original_vehicle_occlusion_mode == "sam_mask":
                    masked_alpha, sam_mask_occlusion = mask_alpha_with_original_vehicle_masks(
                        masked_alpha,
                        bbox_scaled,
                        float(geometry["depth_min_m"]),
                        original_vehicle_mask_observations,
                        args,
                    )
                    bbox_record.update(sam_mask_occlusion)
                alpha_visible_ratio = float(masked_alpha.sum() / max(alpha.sum(), 1e-6))
                if (
                    args.front_occlusion_mode == "filter_and_mask"
                    or args.original_vehicle_occlusion_mode == "sam_mask"
                ) and alpha_visible_ratio <= 1e-4:
                    bbox_record["hidden_reason"] = (
                        "masked_out_by_front_original_vehicle"
                        if int(bbox_record.get("sam_mask_front_occluder_count", 0)) > 0
                        else "masked_out_by_front_occluder"
                    )
                    bbox_record["alpha_visible_ratio_estimate"] = alpha_visible_ratio
                    hidden_insertions.append(bbox_record)
                    continue
                bbox_record["alpha_visible_ratio_estimate"] = alpha_visible_ratio
                bbox_record["visible_ratio_estimate"] = float(
                    min(float(bbox_record["visible_ratio_estimate"]), alpha_visible_ratio)
                )
                bbox_record["bbox_visible_area_estimate"] = float(
                    float(bbox_record["bbox_area"]) * float(bbox_record["visible_ratio_estimate"])
                )
                layers.append(
                    {
                        "insertion_index": insertion_index,
                        "asset_id": item["asset"]["asset_id"],
                        "asset_rgb": asset_rgb,
                        "alpha": masked_alpha,
                        "depth_center_m": float(geometry["depth_center_m"]),
                        "depth_min_m": float(geometry["depth_min_m"]),
                    }
                )
            else:
                bbox_record["alpha_visible_ratio_estimate"] = 1.0
            bboxes.append(bbox_record)

        original_rgb = None
        if need_original_rgb:
            original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        asset_only_bgr = None
        alpha_u8 = None
        if need_asset_layer_export:
            asset_rgb_combined, alpha_combined = compose_layers_on_black((height, width, 3), layers)
            if need_asset_only:
                asset_only_bgr = cv2.cvtColor((np.clip(asset_rgb_combined, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
            if need_asset_alpha:
                alpha_u8 = (np.clip(alpha_combined[..., 0], 0.0, 1.0) * 255.0).astype(np.uint8)

        composite_bgr = None
        if need_composite:
            if original_rgb is None:
                raise RuntimeError("Composite export requested without original RGB loaded.")
            composite_rgb = compose_layers_on_background(original_rgb, layers)
            composite_bgr = cv2.cvtColor((np.clip(composite_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)

        original_bbox = original.copy() if (need_original_bbox or need_comparison) else None
        composite_bbox = composite_bgr.copy() if composite_bgr is not None and (need_composite_bbox or need_comparison) else None
        if original_bbox is not None or composite_bbox is not None:
            for bbox_item in bboxes:
                color = COLORS[bbox_item["insertion_index"] % len(COLORS)]
                label = f"{bbox_item['insertion_index']}:{bbox_item['asset_id']}"
                if original_bbox is not None:
                    original_bbox = draw_bbox(original_bbox, bbox_item["bbox_2d_scaled"], label, color=color)
                if composite_bbox is not None:
                    composite_bbox = draw_bbox(composite_bbox, bbox_item["bbox_2d_scaled"], label, color=color)

        name = f"{out_index:06d}.png"
        if need_original_bbox and original_bbox is not None:
            cv2.imwrite(str(frame_dirs["original_bbox"] / name), original_bbox)
        if need_asset_only and asset_only_bgr is not None:
            cv2.imwrite(str(frame_dirs["asset_only"] / name), asset_only_bgr)
        if need_asset_alpha and alpha_u8 is not None:
            cv2.imwrite(str(frame_dirs["asset_alpha"] / name), alpha_u8)
        if need_composite and composite_bgr is not None:
            cv2.imwrite(str(frame_dirs["composite"] / name), composite_bgr)
        if need_composite_bbox and composite_bbox is not None:
            cv2.imwrite(str(frame_dirs["composite_bbox"] / name), composite_bbox)

        panels = [make_panel("original", original_bbox if original_bbox is not None else original)] if need_comparison else []
        insert_bgr = None
        if need_scene_model:
            scene_bgr = None
            if need_separate_scene_render:
                scene_render = render(camera, scene_model, pipe, bg_scene, scaling_modifier=args.scale_modifier)["render"]
                torch.cuda.synchronize()
                scene_bgr = tensor_to_bgr(scene_render)
            if need_scene_only:
                if scene_bgr is None:
                    raise RuntimeError("scene_only export requested without separate scene render.")
                cv2.imwrite(str(frame_dirs["scene_only"] / name), scene_bgr)
            if need_insert_render:
                if args.insert_render_mode == "joint_scene_render":
                    if joint_scene_model is None:
                        raise RuntimeError("joint_scene_render requested but joint_scene_model is unavailable.")
                    insert_render = render(camera, joint_scene_model, pipe, bg_scene, scaling_modifier=args.scale_modifier)["render"]
                    torch.cuda.synchronize()
                    insert_bgr = tensor_to_bgr(insert_render)
                    del insert_render
                else:
                    if scene_bgr is None:
                        raise RuntimeError("layer_composite insert_render requested without separate scene render.")
                    scene_rgb = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    insert_rgb = compose_layers_on_background(scene_rgb, layers)
                    insert_bgr = cv2.cvtColor((np.clip(insert_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(frame_dirs["insert_render"] / name), insert_bgr)
            if need_comparison:
                if scene_bgr is None:
                    raise RuntimeError("comparison export requested without separate scene render.")
                panels.append(make_panel("scene render", scene_bgr))
                if insert_bgr is not None:
                    panels.append(make_panel("insert render", insert_bgr))
            if need_separate_scene_render:
                del scene_render
        if need_comparison and composite_bbox is not None:
            panels.append(make_panel("asset composite", composite_bbox))
            cv2.imwrite(str(frame_dirs["comparison"] / name), np.concatenate(panels, axis=1))

        records.append(
            {
                "output_index": out_index,
                "frame": frame,
                "bboxes": bboxes,
                "hidden_insertions": hidden_insertions,
            }
        )
        print(
            f"[{out_index + 1}/{len(visible_frames)}] frame={frame:03d} "
            f"visible_insertions={len(bboxes)} hidden_insertions={len(hidden_insertions)}"
        )

        torch.cuda.empty_cache()

    video_outputs = {}
    if args.write_videos:
        videos_dir = out_dir / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)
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
        "coordinate_assumption": coordinate_assumption,
        "num_insertions": len(selected),
        "insert_render_mode": args.insert_render_mode,
        "asset_color_adjustment": asset_color_adjustment,
        "asset_color_tuning_config": None
        if not asset_color_tuning_config
        else asset_color_tuning_config.get("_config_path"),
        "original_vehicle_occlusion_mode": args.original_vehicle_occlusion_mode,
        "original_vehicle_mask_index": None if original_vehicle_mask_index is None else str(original_vehicle_mask_index),
    }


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
    if args.placement_json is not None:
        selection = json.loads(args.placement_json.expanduser().read_text(encoding="utf-8"))
        manifest_path = args.asset_manifest.expanduser().resolve()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["_manifest_path"] = str(manifest_path)
    else:
        assets, manifest = load_asset_choices(args)
        manifest["_manifest_path"] = str(args.asset_manifest.expanduser().resolve())
        selection = select_multiple_candidates(gs_para_dir, camera_index, instances, assets, args)
    apply_manifest_asset_overrides(selection, manifest)
    (out_dir / "placement_selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
    draw_topdown_multi(out_dir / "placement_topdown.png", selection, gs_para_dir, instances)

    render_summary = render_sequence(args, selection, instances)
    summary = {
        "task": "insert_multiple_new_vehicles_auto_free_space",
        "gs_para_dir": str(gs_para_dir),
        "camera_index": camera_index,
        "camera": next((name for name, idx in CAMERA_NAME_TO_INDEX.items() if idx == camera_index), str(camera_index)),
        "asset_manifest": str(args.asset_manifest.expanduser().resolve()),
        "asset_ids": [item["asset"]["asset_id"] for item in selection["selected"]],
        "requested_num_insertions": int(args.num_insertions),
        "min_successful_insertions": int(args.min_successful_insertions),
        "placement_policy": args.placement_policy,
        "placement_attempts": args.placement_attempts,
        "seed": args.seed,
        "asset_rotation_offset_deg": {
            "yaw": args.asset_yaw_offset_deg,
            "pitch": args.asset_pitch_offset_deg,
            "roll": args.asset_roll_offset_deg,
        },
        "constraints": {
            "min_ego_clearance_m": args.min_ego_clearance,
            "min_vehicle_clearance_m": args.min_vehicle_clearance,
            "min_insert_clearance_m": args.min_insert_clearance,
            "max_insert_bbox_iou": args.max_insert_bbox_iou,
            "max_vehicle_mask_overlap": args.max_vehicle_mask_overlap,
            "road_boundary_filter": args.road_boundary_filter,
            "road_boundary_forward_window_m": args.road_boundary_forward_window,
            "road_boundary_neighbor_k": args.road_boundary_neighbor_k,
            "road_boundary_min_neighbors": args.road_boundary_min_neighbors,
            "road_boundary_tolerance_m": args.road_boundary_tolerance,
            "road_boundary_width_factor": args.road_boundary_width_factor,
            "front_occlusion_mode": args.front_occlusion_mode,
            "front_depth_margin_m": args.front_depth_margin_m,
            "max_front_occlusion_ratio": args.max_front_occlusion_ratio,
            "min_visible_bbox_ratio": args.min_visible_bbox_ratio,
            "front_occluder_padding_px": args.front_occluder_padding_px,
            "original_vehicle_occlusion_mode": args.original_vehicle_occlusion_mode,
            "original_vehicle_mask_root": None
            if args.original_vehicle_mask_root is None
            else str(args.original_vehicle_mask_root.expanduser().resolve()),
            "original_vehicle_mask_index": None
            if args.original_vehicle_mask_index is None
            else str(args.original_vehicle_mask_index.expanduser().resolve()),
            "original_vehicle_mask_alpha_threshold": args.original_vehicle_mask_alpha_threshold,
            "object_size_lwh": list(args.object_size),
        },
        "manifest_num_assets": len(manifest.get("assets", [])),
        "placements": selection["selected"],
        "selection_warning": selection.get("selection_warning"),
        "top_candidates_count": len(selection["top_candidates"]),
        "render": render_summary,
        "render_frame_mode": args.render_frame_mode,
        "insert_render_mode": args.insert_render_mode,
        "asset_color_adjustment": asset_color_adjustment_from_args(args),
        "asset_color_tuning_config": None
        if args.asset_color_tuning_config is None
        else str(args.asset_color_tuning_config.expanduser().resolve()),
    }
    if args.apply_affine:
        summary["affine_videos"] = apply_affine_outputs(args, summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "summary": str(out_dir / "summary.json"),
                "videos": render_summary["videos"],
                "affine_videos": summary.get("affine_videos", {}),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
