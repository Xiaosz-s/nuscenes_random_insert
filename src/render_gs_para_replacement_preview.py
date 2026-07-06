#!/usr/bin/env python3
"""Render one replacement preview using the DriveStudio-style gs_para files."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from plyfile import PlyData


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
DATA_ROOT = (
    WORKSPACE_ROOT
    / "00_dataset/vehicle_asset_replay/nuscenes_f050_random_insert_v003_rgb_composite_multicam_build_data"
)
ASSET_ROOT = WORKSPACE_ROOT / "00_dataset/self/Gauss_Vehicle_Assets/vehicle_assets"
OUTPUT_ROOT = PROJECT_ROOT / "output"
DEFAULT_GS_DIR = WORKSPACE_ROOT / "gaussian-splatting"
DEFAULT_GS_PARA_DIR = DATA_ROOT / "gs_para"
DEFAULT_SCENE_PLY = DATA_ROOT / "nusences_generalization/scene_full_f050.ply"
DEFAULT_ASSET_PLY = ASSET_ROOT / "7_QZF2690_mesh2splat.ply"
DEFAULT_OUT_DIR = OUTPUT_ROOT / "gs_para_replacement_preview_7_QZF2690_cam0"


CAMERA_NAME_TO_INDEX = {
    "CAM_FRONT": 0,
    "CAM_FRONT_LEFT": 1,
    "CAM_FRONT_RIGHT": 2,
    "CAM_BACK_LEFT": 3,
    "CAM_BACK_RIGHT": 4,
    "CAM_BACK": 5,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gs-para-dir", type=Path, default=DEFAULT_GS_PARA_DIR)
    parser.add_argument("--gs-dir", type=Path, default=DEFAULT_GS_DIR)
    parser.add_argument("--scene-ply", type=Path, default=DEFAULT_SCENE_PLY)
    parser.add_argument("--asset-ply", type=Path, default=DEFAULT_ASSET_PLY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--camera", default="CAM_FRONT")
    parser.add_argument("--instance-index", type=int, default=None, help="Numeric key in instances_info.json, e.g. 2.")
    parser.add_argument("--prefer-class", default="vehicle.car,vehicle.truck,vehicle.construction,vehicle.bus,vehicle.trailer")
    parser.add_argument("--resolution-scale", type=float, default=1.0)
    parser.add_argument("--target-length-scale", action="store_true", default=True)
    parser.add_argument("--no-target-length-scale", dest="target_length_scale", action="store_false")
    parser.add_argument("--extra-scale", type=float, default=1.0)
    parser.add_argument("--asset-yaw-offset-deg", type=float, default=0.0)
    parser.add_argument("--asset-pitch-offset-deg", type=float, default=0.0)
    parser.add_argument("--asset-roll-offset-deg", type=float, default=90.0)
    parser.add_argument(
        "--scene-coordinate",
        choices=("lidar0_local", "camera0_local", "global", "translation0_local"),
        default="camera0_local",
        help="Coordinate transform applied to gs_para world poses before rendering.",
    )
    parser.add_argument("--skip-scene", action="store_true", help="Only render asset and original-image composite.")
    parser.add_argument("--scale-modifier", type=float, default=1.0)
    parser.add_argument("--white-background", action="store_true")
    parser.add_argument("--antialiasing", action="store_true")
    return parser.parse_args()


def add_gaussian_splatting_to_path(gs_dir: Path) -> None:
    if not gs_dir.exists():
        raise FileNotFoundError(gs_dir)
    sys.path.insert(0, str(gs_dir))


def infer_sh_degree(ply_path: Path) -> int:
    ply = PlyData.read(str(ply_path), mmap=True)
    rest = [p.name for p in ply["vertex"].properties if p.name.startswith("f_rest_")]
    coeffs = (len(rest) + 3) // 3
    degree = int(round(math.sqrt(coeffs) - 1))
    if 3 * (degree + 1) ** 2 - 3 != len(rest):
        raise ValueError(f"Cannot infer SH degree from {ply_path}")
    return degree


def matrix_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    m = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    else:
        axis = int(np.argmax(np.diag(m)))
        if axis == 0:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif axis == 1:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / (np.linalg.norm(q) + 1e-12)


def yaw_from_rotation(rotation: np.ndarray) -> float:
    return float(math.atan2(rotation[1, 0], rotation[0, 0]))


def rotation_offsets(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def load_intrinsic(gs_para_dir: Path, camera_index: int) -> np.ndarray:
    values = np.loadtxt(gs_para_dir / "intrinsics" / f"{camera_index}.txt", dtype=np.float64).reshape(-1)
    if values.size >= 4:
        fx, fy, cx, cy = values[:4]
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    if values.size == 9:
        return values.reshape(3, 3)
    raise ValueError(f"Unsupported intrinsic format for camera {camera_index}: {values.shape}")


def load_instances(gs_para_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    instances = json.loads((gs_para_dir / "instances" / "instances_info.json").read_text())
    frame_instances = json.loads((gs_para_dir / "instances" / "frame_instances.json").read_text())
    return instances, frame_instances


def frame_annotation(item: dict[str, Any], frame: int) -> dict[str, Any] | None:
    annotations = item["frame_annotations"]
    frames = annotations["frame_idx"]
    if frame not in frames:
        return None
    idx = frames.index(frame)
    return {
        "frame_idx": frame,
        "obj_to_world": np.asarray(annotations["obj_to_world"][idx], dtype=np.float64),
        "box_size": np.asarray(annotations["box_size"][idx], dtype=np.float64),
    }


def box_corners(box_size: np.ndarray) -> np.ndarray:
    length, width, height = [float(v) for v in box_size]
    xs = (-length * 0.5, length * 0.5)
    ys = (-width * 0.5, width * 0.5)
    zs = (-height * 0.5, height * 0.5)
    return np.array([[x, y, z, 1.0] for x in xs for y in ys for z in zs], dtype=np.float64).T


def project_points(world_points: np.ndarray, world_to_camera: np.ndarray, intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    homogeneous = np.concatenate((world_points, np.ones((world_points.shape[0], 1), dtype=np.float64)), axis=1)
    cam = (world_to_camera @ homogeneous.T).T[:, :3]
    z = cam[:, 2]
    valid = z > 0.1
    uv = np.empty((world_points.shape[0], 2), dtype=np.float64)
    uv[:, 0] = intrinsic[0, 0] * cam[:, 0] / np.maximum(z, 1e-8) + intrinsic[0, 2]
    uv[:, 1] = intrinsic[1, 1] * cam[:, 1] / np.maximum(z, 1e-8) + intrinsic[1, 2]
    return uv, valid


def projected_bbox(obj_to_world: np.ndarray, box_size: np.ndarray, world_to_camera: np.ndarray, intrinsic: np.ndarray) -> list[float] | None:
    corners_world = (obj_to_world @ box_corners(box_size)).T[:, :3]
    uv, valid = project_points(corners_world, world_to_camera, intrinsic)
    if int(valid.sum()) < 4:
        return None
    uv = uv[valid]
    x1, y1 = uv.min(axis=0)
    x2, y2 = uv.max(axis=0)
    return [float(x1), float(y1), float(x2), float(y2)]


def bbox_area_clipped(bbox: list[float], width: int, height: int) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, min(width, x2) - max(0.0, x1)) * max(0.0, min(height, y2) - max(0.0, y1))


def choose_gs_para_target(
    instances: dict[str, Any],
    frame_instances: dict[str, Any],
    frame: int,
    world_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    width: int,
    height: int,
    instance_index: int | None,
    prefer_class: str,
) -> tuple[str, dict[str, Any], dict[str, Any], list[float]]:
    frame_ids = [str(v) for v in frame_instances[str(frame)]]
    if instance_index is not None:
        frame_ids = [str(instance_index)]
    preferences = [item.strip() for item in prefer_class.split(",") if item.strip()]
    candidates = []
    for key in frame_ids:
        item = instances[key]
        annotation = frame_annotation(item, frame)
        if annotation is None or not item["class_name"].startswith("vehicle"):
            continue
        bbox = projected_bbox(annotation["obj_to_world"], annotation["box_size"], world_to_camera, intrinsic)
        if bbox is None:
            continue
        area = bbox_area_clipped(bbox, width, height)
        if area <= 50.0:
            continue
        class_rank = preferences.index(item["class_name"]) if item["class_name"] in preferences else len(preferences)
        x1, y1, x2, y2 = bbox
        unclipped = int(x1 > 8 and y1 > 8 and x2 < width - 8 and y2 < height - 8)
        candidates.append((class_rank, -unclipped, -area, key, item, annotation, bbox))
    if not candidates:
        raise ValueError(f"No visible vehicle target found for frame={frame}, instance_index={instance_index}")
    _, _, _, key, item, annotation, bbox = min(candidates)
    return key, item, annotation, bbox


def coordinate_transform(gs_para_dir: Path, mode: str) -> tuple[np.ndarray, str]:
    if mode == "global":
        return np.eye(4, dtype=np.float64), "gs_para world coordinates without scene-local conversion"
    if mode == "lidar0_local":
        lidar0 = np.loadtxt(gs_para_dir / "lidar_pose" / "000.txt", dtype=np.float64)
        return np.linalg.inv(lidar0), "scene local = inverse(gs_para/lidar_pose/000.txt) * gs_para world"
    if mode == "camera0_local":
        camera0 = np.loadtxt(gs_para_dir / "extrinsics" / "000_0.txt", dtype=np.float64)
        return np.linalg.inv(camera0), "scene local = inverse(gs_para/extrinsics/000_0.txt) * gs_para world"
    if mode == "translation0_local":
        lidar0 = np.loadtxt(gs_para_dir / "lidar_pose" / "000.txt", dtype=np.float64)
        transform = np.eye(4, dtype=np.float64)
        transform[:3, 3] = -lidar0[:3, 3]
        return transform, "scene local = gs_para world minus lidar_pose/000 translation"
    raise ValueError(mode)


def make_opencv_projection(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    znear: float,
    zfar: float,
) -> torch.Tensor:
    proj = torch.zeros((4, 4), dtype=torch.float32, device="cuda")
    proj[0, 0] = 2.0 * fx / width
    proj[1, 1] = 2.0 * fy / height
    proj[0, 2] = 2.0 * cx / width - 1.0
    proj[1, 2] = 2.0 * cy / height - 1.0
    proj[2, 2] = zfar / (zfar - znear)
    proj[2, 3] = -(zfar * znear) / (zfar - znear)
    proj[3, 2] = 1.0
    return proj.transpose(0, 1).contiguous()


def make_render_camera(world_to_camera_cv: np.ndarray, width: int, height: int, intrinsic: np.ndarray):
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    cam = SimpleNamespace()
    cam.image_width = int(width)
    cam.image_height = int(height)
    cam.FoVx = 2.0 * math.atan(width / (2.0 * fx))
    cam.FoVy = 2.0 * math.atan(height / (2.0 * fy))
    world_view = torch.tensor(world_to_camera_cv, dtype=torch.float32, device="cuda").transpose(0, 1).contiguous()
    projection = make_opencv_projection(width, height, fx, fy, cx, cy, 0.01, 1000.0)
    cam.world_view_transform = world_view
    cam.full_proj_transform = world_view.unsqueeze(0).bmm(projection.unsqueeze(0)).squeeze(0)
    cam.camera_center = world_view.inverse()[3, :3]
    return cam


def tensor_to_bgr(image: torch.Tensor) -> np.ndarray:
    rgb = (image.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def draw_bbox(image: np.ndarray, bbox: list[float], label: str) -> np.ndarray:
    out = image.copy()
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cv2.rectangle(out, (x1, y1), (x2, y2), (30, 220, 255), 3, cv2.LINE_AA)
    cv2.putText(out, label, (max(0, x1), max(28, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 220, 255), 2, cv2.LINE_AA)
    return out


def make_comparison(panels: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    height = min(image.shape[0] for _, image in panels)
    width = min(image.shape[1] for _, image in panels)
    rendered = []
    for label, image in panels:
        panel = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        overlay = panel.copy()
        cv2.rectangle(overlay, (0, 0), (width, 48), (255, 255, 255), -1)
        cv2.addWeighted(overlay, 0.78, panel, 0.22, 0, panel)
        cv2.putText(panel, label, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
        rendered.append(panel)
    cv2.imwrite(str(out_path), np.concatenate(rendered, axis=1))


def quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


class SceneWithReplacement(nn.Module):
    def __init__(
        self,
        scene_model: Any,
        asset_model: Any,
        asset_rotation: np.ndarray,
        asset_translation: np.ndarray,
        asset_scale: float,
        asset_gaussian_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.max_sh_degree = scene_model.max_sh_degree
        self.active_sh_degree = scene_model.active_sh_degree
        self.spatial_lr_scale = 0.0

        self.register_buffer("scene_xyz", scene_model._xyz.detach().clone())
        self.register_buffer("scene_features_dc", scene_model._features_dc.detach().clone())
        self.register_buffer("scene_features_rest", scene_model._features_rest.detach().clone())
        self.register_buffer("scene_opacity_raw", scene_model._opacity.detach().clone())
        self.register_buffer("scene_scaling_raw", scene_model._scaling.detach().clone())
        self.register_buffer("scene_rotation_raw", F.normalize(scene_model._rotation.detach().clone(), dim=1))

        asset_xyz = asset_model._xyz.detach().clone()
        mins = asset_xyz.min(dim=0).values
        maxs = asset_xyz.max(dim=0).values
        center = (mins + maxs) * 0.5
        gaussian_scale = asset_scale if asset_gaussian_scale is None else asset_gaussian_scale
        scaling_raw, fallback_radius, used_fallback = scaled_asset_scaling_raw(asset_model, gaussian_scale)
        self.register_buffer("asset_xyz_centered", asset_xyz - center)
        self.register_buffer("asset_features_dc", asset_model._features_dc.detach().clone())
        self.register_buffer("asset_features_rest", asset_model._features_rest.detach().clone())
        self.register_buffer("asset_opacity_raw", asset_model._opacity.detach().clone())
        self.register_buffer("asset_scaling_raw", scaling_raw)
        self.register_buffer("asset_rotation_raw", F.normalize(asset_model._rotation.detach().clone(), dim=1))
        self.register_buffer("asset_rotation", torch.tensor(asset_rotation, dtype=torch.float32, device="cuda"))
        self.register_buffer("asset_translation", torch.tensor(asset_translation, dtype=torch.float32, device="cuda"))
        q = matrix_to_quat_wxyz(asset_rotation)
        self.register_buffer("asset_rotation_quat", torch.tensor(q, dtype=torch.float32, device="cuda").view(1, 4))
        self.asset_scale = float(asset_scale)
        self.asset_gaussian_scale = float(gaussian_scale)
        self.asset_gaussian_base_radius = fallback_radius
        self.asset_gaussian_scale_fallback_used = used_fallback

    @property
    def get_xyz(self) -> torch.Tensor:
        asset_xyz = self.asset_xyz_centered * self.asset_scale
        asset_xyz = asset_xyz @ self.asset_rotation.transpose(0, 1) + self.asset_translation
        return torch.cat((self.scene_xyz, asset_xyz), dim=0)

    @property
    def get_features(self) -> torch.Tensor:
        scene_features = torch.cat((self.scene_features_dc, self.scene_features_rest), dim=1)
        asset_features = torch.cat((self.asset_features_dc, self.asset_features_rest), dim=1)
        return torch.cat((scene_features, asset_features), dim=0)

    @property
    def get_opacity(self) -> torch.Tensor:
        return torch.sigmoid(torch.cat((self.scene_opacity_raw, self.asset_opacity_raw), dim=0))

    @property
    def get_scaling(self) -> torch.Tensor:
        return torch.exp(torch.cat((self.scene_scaling_raw, self.asset_scaling_raw), dim=0))

    @property
    def get_rotation(self) -> torch.Tensor:
        asset_q = self.asset_rotation_quat.expand(self.asset_rotation_raw.shape[0], 4)
        asset_rot = quat_mul_wxyz(asset_q, self.asset_rotation_raw)
        return F.normalize(torch.cat((self.scene_rotation_raw, asset_rot), dim=0), dim=1)


def estimate_gaussian_base_radius(asset_xyz: torch.Tensor) -> float:
    extent = asset_xyz.max(dim=0).values - asset_xyz.min(dim=0).values
    l, w, h = [max(float(v), 1e-8) for v in extent]
    surface_area = 2.0 * (l * w + l * h + w * h)
    return max(math.sqrt(surface_area / max(int(asset_xyz.shape[0]), 1)), 1e-6)


def scaled_asset_scaling_raw(asset_model: Any, gaussian_scale: float) -> tuple[torch.Tensor, float, bool]:
    raw = asset_model._scaling.detach().clone()
    valid = torch.isfinite(raw) & (raw > -80.0)
    fallback_radius = estimate_gaussian_base_radius(asset_model._xyz.detach())
    fallback_raw = torch.full_like(raw, math.log(fallback_radius))
    raw = torch.where(valid, raw, fallback_raw)
    return raw + math.log(max(float(gaussian_scale), 1e-8)), fallback_radius, bool((~valid).any().item())


class TransformedAsset(nn.Module):
    def __init__(
        self,
        asset_model: Any,
        asset_rotation: np.ndarray,
        asset_translation: np.ndarray,
        asset_scale: float,
        asset_gaussian_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.max_sh_degree = asset_model.max_sh_degree
        self.active_sh_degree = asset_model.active_sh_degree
        self.spatial_lr_scale = 0.0

        asset_xyz = asset_model._xyz.detach().clone()
        mins = asset_xyz.min(dim=0).values
        maxs = asset_xyz.max(dim=0).values
        center = (mins + maxs) * 0.5
        gaussian_scale = asset_scale if asset_gaussian_scale is None else asset_gaussian_scale
        scaling_raw, fallback_radius, used_fallback = scaled_asset_scaling_raw(asset_model, gaussian_scale)
        self.register_buffer("asset_xyz_centered", asset_xyz - center)
        self.register_buffer("asset_features_dc", asset_model._features_dc.detach().clone())
        self.register_buffer("asset_features_rest", asset_model._features_rest.detach().clone())
        self.register_buffer("asset_opacity_raw", asset_model._opacity.detach().clone())
        self.register_buffer("asset_scaling_raw", scaling_raw)
        self.register_buffer("asset_rotation_raw", F.normalize(asset_model._rotation.detach().clone(), dim=1))
        self.register_buffer("asset_rotation", torch.tensor(asset_rotation, dtype=torch.float32, device="cuda"))
        self.register_buffer("asset_translation", torch.tensor(asset_translation, dtype=torch.float32, device="cuda"))
        q = matrix_to_quat_wxyz(asset_rotation)
        self.register_buffer("asset_rotation_quat", torch.tensor(q, dtype=torch.float32, device="cuda").view(1, 4))
        self.asset_scale = float(asset_scale)
        self.asset_gaussian_scale = float(gaussian_scale)
        self.asset_gaussian_base_radius = fallback_radius
        self.asset_gaussian_scale_fallback_used = used_fallback

    @property
    def get_xyz(self) -> torch.Tensor:
        asset_xyz = self.asset_xyz_centered * self.asset_scale
        return asset_xyz @ self.asset_rotation.transpose(0, 1) + self.asset_translation

    @property
    def get_features(self) -> torch.Tensor:
        return torch.cat((self.asset_features_dc, self.asset_features_rest), dim=1)

    @property
    def get_opacity(self) -> torch.Tensor:
        return torch.sigmoid(self.asset_opacity_raw)

    @property
    def get_scaling(self) -> torch.Tensor:
        return torch.exp(self.asset_scaling_raw)

    @property
    def get_rotation(self) -> torch.Tensor:
        asset_q = self.asset_rotation_quat.expand(self.asset_rotation_raw.shape[0], 4)
        return F.normalize(quat_mul_wxyz(asset_q, self.asset_rotation_raw), dim=1)


def main() -> None:
    args = parse_args()
    gs_para_dir = args.gs_para_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    torch.cuda.set_device(0)
    torch.set_grad_enabled(False)

    camera_index = CAMERA_NAME_TO_INDEX.get(args.camera, None)
    if camera_index is None:
        camera_index = int(args.camera)

    image_path = gs_para_dir / "images" / f"{args.frame:03d}_{camera_index}.jpg"
    original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if original is None:
        raise FileNotFoundError(image_path)
    full_height, full_width = original.shape[:2]

    c2w_world = np.loadtxt(gs_para_dir / "extrinsics" / f"{args.frame:03d}_{camera_index}.txt", dtype=np.float64)
    world_to_camera_world = np.linalg.inv(c2w_world)
    intrinsic = load_intrinsic(gs_para_dir, camera_index)

    instances, frame_instances = load_instances(gs_para_dir)
    target_key, target_item, target_annotation, bbox = choose_gs_para_target(
        instances,
        frame_instances,
        args.frame,
        world_to_camera_world,
        intrinsic,
        full_width,
        full_height,
        args.instance_index,
        args.prefer_class,
    )

    local_from_world, coordinate_assumption = coordinate_transform(gs_para_dir, args.scene_coordinate)
    c2w_local = local_from_world @ c2w_world
    world_to_camera_local = np.linalg.inv(c2w_local)
    asset_to_world = target_annotation["obj_to_world"]
    asset_to_local = local_from_world @ asset_to_world
    asset_offset_rotation = rotation_offsets(
        args.asset_yaw_offset_deg,
        args.asset_pitch_offset_deg,
        args.asset_roll_offset_deg,
    )
    asset_rotation = asset_to_local[:3, :3] @ asset_offset_rotation
    asset_translation = asset_to_local[:3, 3]

    width = int(round(full_width * args.resolution_scale))
    height = int(round(full_height * args.resolution_scale))
    intrinsic_scaled = intrinsic.copy()
    intrinsic_scaled[0, :] *= args.resolution_scale
    intrinsic_scaled[1, :] *= args.resolution_scale
    if args.resolution_scale != 1.0:
        original = cv2.resize(original, (width, height), interpolation=cv2.INTER_AREA)
        bbox_scaled = [v * args.resolution_scale for v in bbox]
    else:
        bbox_scaled = bbox
    camera = make_render_camera(world_to_camera_local, width, height, intrinsic_scaled)

    add_gaussian_splatting_to_path(args.gs_dir.expanduser().resolve())
    from gaussian_renderer import GaussianModel, render

    asset_ply = args.asset_ply.expanduser().resolve()
    asset_sh_degree = infer_sh_degree(asset_ply)
    asset_model = GaussianModel(asset_sh_degree)
    asset_model.load_ply(str(asset_ply))
    asset_extent = (asset_model._xyz.detach().max(dim=0).values - asset_model._xyz.detach().min(dim=0).values).cpu().numpy()
    target_length = float(target_annotation["box_size"][0])
    scale = float(args.extra_scale)
    if args.target_length_scale:
        scale *= target_length / max(float(asset_extent[0]), 1e-8)

    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=args.antialiasing)
    bg_black = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device="cuda")
    bg_white = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")

    asset_only = TransformedAsset(asset_model, asset_rotation, asset_translation, scale)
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

    original_bbox = draw_bbox(original, bbox_scaled, f"replace {target_key}: {target_item['class_name']}")
    composite_bbox = draw_bbox(composite_bgr, bbox_scaled, f"replace {target_key}: {target_item['class_name']}")
    cv2.imwrite(str(out_dir / "original.png"), original)
    cv2.imwrite(str(out_dir / "original_bbox.png"), original_bbox)
    cv2.imwrite(str(out_dir / "asset_only.png"), asset_only_bgr)
    cv2.imwrite(str(out_dir / "asset_alpha.png"), alpha_u8)
    cv2.imwrite(str(out_dir / "original_with_asset_composite.png"), composite_bgr)
    cv2.imwrite(str(out_dir / "original_with_asset_composite_bbox.png"), composite_bbox)

    comparison_panels = [
        ("original", original_bbox),
        ("asset composite", composite_bbox),
        ("asset alpha", cv2.cvtColor(alpha_u8, cv2.COLOR_GRAY2BGR)),
    ]

    scene_summary: dict[str, Any] | None = None
    if not args.skip_scene:
        scene_ply = args.scene_ply.expanduser().resolve()
        scene_sh_degree = infer_sh_degree(scene_ply)
        if scene_sh_degree != asset_sh_degree:
            raise ValueError(f"SH degree mismatch: scene={scene_sh_degree}, asset={asset_sh_degree}")
        scene_model = GaussianModel(scene_sh_degree)
        scene_model.load_ply(str(scene_ply))
        replacement_scene = SceneWithReplacement(scene_model, asset_model, asset_rotation, asset_translation, scale)
        bg = bg_white if args.white_background else bg_black
        scene_render = render(camera, scene_model, pipe, bg, scaling_modifier=args.scale_modifier)["render"]
        torch.cuda.synchronize()
        replacement_render = render(camera, replacement_scene, pipe, bg, scaling_modifier=args.scale_modifier)["render"]
        torch.cuda.synchronize()
        scene_bgr = tensor_to_bgr(scene_render)
        replacement_bgr = tensor_to_bgr(replacement_render)
        cv2.imwrite(str(out_dir / "scene_only.png"), scene_bgr)
        cv2.imwrite(str(out_dir / "replacement_render.png"), replacement_bgr)
        comparison_panels = [
            ("original", original_bbox),
            ("scene render", scene_bgr),
            ("replacement render", replacement_bgr),
            ("asset composite", composite_bbox),
        ]
        scene_summary = {
            "scene_ply": str(scene_ply),
            "scene_coordinate": args.scene_coordinate,
            "coordinate_assumption": coordinate_assumption,
            "scene_only": str(out_dir / "scene_only.png"),
            "replacement_render": str(out_dir / "replacement_render.png"),
        }

    make_comparison(comparison_panels, out_dir / "comparison.png")

    summary = {
        "gs_para_dir": str(gs_para_dir),
        "frame": args.frame,
        "camera_index": camera_index,
        "camera_name": next((name for name, idx in CAMERA_NAME_TO_INDEX.items() if idx == camera_index), str(camera_index)),
        "image_path": str(image_path),
        "target": {
            "instance_index": target_key,
            "instance_id": target_item["id"],
            "class_name": target_item["class_name"],
            "bbox_2d": bbox,
            "box_size_lwh": target_annotation["box_size"].tolist(),
            "obj_to_world": target_annotation["obj_to_world"].tolist(),
            "yaw_world_deg": math.degrees(yaw_from_rotation(target_annotation["obj_to_world"][:3, :3])),
        },
        "asset_ply": str(asset_ply),
        "asset_rotation_offset_deg": {
            "yaw": args.asset_yaw_offset_deg,
            "pitch": args.asset_pitch_offset_deg,
            "roll": args.asset_roll_offset_deg,
        },
        "asset_extent_xyz_before_scale": asset_extent.tolist(),
        "asset_uniform_scale": scale,
        "asset_gaussian_scale": scale,
        "scene": scene_summary,
        "camera": {
            "intrinsic": intrinsic.tolist(),
            "c2w_world_from_gs_para_extrinsics": c2w_world.tolist(),
            "world_to_camera_cv": world_to_camera_world.tolist(),
            "render_coordinate_assumption": coordinate_assumption,
            "local_from_world": local_from_world.tolist(),
            "c2w_local": c2w_local.tolist(),
            "world_to_camera_local": world_to_camera_local.tolist(),
        },
        "outputs": {
            "original": str(out_dir / "original.png"),
            "original_bbox": str(out_dir / "original_bbox.png"),
            "asset_only": str(out_dir / "asset_only.png"),
            "asset_alpha": str(out_dir / "asset_alpha.png"),
            "original_with_asset_composite": str(out_dir / "original_with_asset_composite.png"),
            "original_with_asset_composite_bbox": str(out_dir / "original_with_asset_composite_bbox.png"),
            "comparison": str(out_dir / "comparison.png"),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
