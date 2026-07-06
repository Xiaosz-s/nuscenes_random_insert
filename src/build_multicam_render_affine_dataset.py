#!/usr/bin/env python3
"""Build a camera-only nuScenes-style dataset from multi-camera insert renders."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
DATA_ROOT = (
    WORKSPACE_ROOT
    / "00_dataset/vehicle_asset_replay/nuscenes_f050_random_insert_v003_rgb_composite_multicam_build_data"
)
OUTPUT_ROOT = PROJECT_ROOT / "output"
DEFAULT_SOURCE_ROOT = DATA_ROOT
DEFAULT_RENDER_ROOT = OUTPUT_ROOT / "random_insert_dataset_v003_rgb_composite_scaled_allcams"
DEFAULT_OUT_DIR = OUTPUT_ROOT / "random_insert_v003_gs_render_multicam"
DEFAULT_IMAGE_SUBDIR = "frames/insert_render"
DEFAULT_CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
]
DEFAULT_GRID_ORDER = [
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--render-root", type=Path, default=DEFAULT_RENDER_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS)
    parser.add_argument("--image-subdir", default=DEFAULT_IMAGE_SUBDIR)
    parser.add_argument("--dataset-title", default=None)
    parser.add_argument("--image-description", default=None)
    parser.add_argument("--annotation-source", default=None)
    parser.add_argument("--preview-label", default=None)
    parser.add_argument("--annotation-min-bbox-area", type=float, default=500.0)
    parser.add_argument("--jpg-quality", type=int, default=95)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--skip-preview-assets", action="store_true")
    parser.add_argument("--skip-render-summaries", action="store_true")
    parser.add_argument("--skip-readme", action="store_true")
    parser.add_argument(
        "--drop-original-annotations",
        action="store_true",
        help="Only keep synthetic annotations. By default original nuScenes annotations are retained.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def make_token(prefix: str, *parts: object) -> str:
    raw = "::".join([prefix, *[str(part) for part in parts]])
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def default_image_description(image_subdir: str) -> str:
    leaf = Path(image_subdir).name
    if leaf == "insert_render":
        return "3DGS 场景与插入资产一起渲染出的整场景图，不使用原始 RGB 背景拼接"
    if leaf == "insert_render_affine":
        return "GS 渲染并经过 affine 颜色校正后的图，不使用原视 RGB 拼接图"
    if leaf == "original_with_inserted_asset":
        return "原始 RGB 背景上 alpha 贴入渲染车辆资产的 composite 图"
    if leaf == "original_with_inserted_asset_sam_occluded":
        return "原始 RGB 背景上贴入车辆资产，并用关联到 instance_token 的原车 SAM mask 按深度遮挡插入车辆"
    if leaf == "original_with_inserted_asset_vehicle_affine":
        return "原始 RGB 背景上贴入车辆层；仅车辆层做 affine，背景不做 affine；永久资产缩放已生效"
    return f"`{image_subdir}` 中的渲染输出"


def default_preview_label(image_subdir: str) -> str:
    leaf = Path(image_subdir).name
    if leaf == "insert_render":
        return "gs_render"
    if leaf == "insert_render_affine":
        return "gs_render_affine"
    if leaf == "original_with_inserted_asset":
        return "rgb_composite"
    if leaf == "original_with_inserted_asset_sam_occluded":
        return "rgb_composite_sam_occluded"
    if leaf == "original_with_inserted_asset_vehicle_affine":
        return "rgb_composite_vehicle_affine"
    return leaf.replace(" ", "_").replace("/", "_")


def default_annotation_source(image_subdir: str) -> str:
    leaf = Path(image_subdir).name
    if leaf == "insert_render":
        return "multi_camera_insert_gs_render"
    if leaf == "insert_render_affine":
        return "multi_camera_insert_gs_render_affine"
    if leaf == "original_with_inserted_asset_vehicle_affine":
        return "multi_camera_insert_rgb_composite_vehicle_affine_scaled"
    if leaf == "original_with_inserted_asset_sam_occluded":
        return "multi_camera_insert_rgb_composite_sam_original_vehicle_occluded"
    return f"multi_camera_insert_{default_preview_label(image_subdir)}"


def yaw_to_quat_wxyz(yaw_deg: float) -> list[float]:
    yaw = math.radians(float(yaw_deg))
    return [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]


def channel_for_sample_data(
    record: dict[str, Any],
    sensors: dict[str, Any],
    calibrated: dict[str, Any],
) -> str:
    calibrated_sensor = calibrated[record["calibrated_sensor_token"]]
    return sensors[calibrated_sensor["sensor_token"]]["channel"]


def visibility_for_area(area: float) -> str:
    if area >= 10000.0:
        return "4"
    if area >= 3000.0:
        return "3"
    return "2"


def visibility_for_ratio(ratio: float) -> str:
    if ratio >= 0.8:
        return "4"
    if ratio >= 0.6:
        return "3"
    if ratio >= 0.4:
        return "2"
    return "1"


def make_video(frame_dir: Path, out_path: Path, fps: float) -> None:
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
            str(frame_dir / "%06d.jpg"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ],
        check=True,
    )


def make_video_from_files(image_paths: list[Path], out_path: Path, fps: float) -> None:
    temp_dir = out_path.parent / f"{out_path.stem}_frames"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(image_paths):
        shutil.copy2(path, temp_dir / f"{index:06d}.jpg")
    make_video(temp_dir, out_path, fps)
    shutil.rmtree(temp_dir)


def add_label(image: np.ndarray, label: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (240, 34), (0, 0, 0), thickness=-1)
    cv2.putText(
        out,
        label,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def make_multicam_grid_video(
    images_by_camera: dict[str, list[Path]],
    camera_order: list[str],
    out_path: Path,
    fps: float,
) -> None:
    available = [camera for camera in camera_order if camera in images_by_camera]
    if len(available) < 2:
        return
    num_frames = min(len(images_by_camera[camera]) for camera in available)
    temp_dir = out_path.parent / f"{out_path.stem}_frames"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    cell_size = (534, 300)
    for frame_idx in range(num_frames):
        cells = []
        for camera in available:
            image = cv2.imread(str(images_by_camera[camera][frame_idx]), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(images_by_camera[camera][frame_idx])
            image = cv2.resize(image, cell_size, interpolation=cv2.INTER_AREA)
            cells.append(add_label(image, camera))
        while len(cells) < 6:
            cells.append(np.zeros((cell_size[1], cell_size[0], 3), dtype=np.uint8))
        row0 = np.concatenate(cells[:3], axis=1)
        row1 = np.concatenate(cells[3:6], axis=1)
        grid = np.concatenate([row0, row1], axis=0)
        cv2.imwrite(str(temp_dir / f"{frame_idx:06d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 95])

    make_video(temp_dir, out_path, fps)
    shutil.rmtree(temp_dir)


def sorted_keyframe_sample_data(
    sample_data_all: list[dict[str, Any]],
    sensors: dict[str, Any],
    calibrated: dict[str, Any],
    camera: str,
) -> list[dict[str, Any]]:
    records = [
        item
        for item in sample_data_all
        if item.get("is_key_frame")
        and channel_for_sample_data(item, sensors, calibrated) == camera
        and item["filename"].startswith(f"samples/{camera}/")
    ]
    records.sort(key=lambda item: item["timestamp"])
    return records


def copy_rendered_camera_images(
    camera: str,
    camera_sample_data: list[dict[str, Any]],
    render_root: Path,
    image_subdir: str,
    out_dir: Path,
    jpg_quality: int,
) -> list[Path]:
    frame_dir = render_root / camera / image_subdir
    frame_paths = sorted(frame_dir.glob("*.png"))
    if len(camera_sample_data) > len(frame_paths):
        raise RuntimeError(
            f"{camera} has {len(camera_sample_data)} keyframes but only "
            f"{len(frame_paths)} rendered frames in {frame_dir}"
        )

    written_paths = []
    for index, record in enumerate(camera_sample_data):
        src = frame_dir / f"{index:06d}.png"
        dst = out_dir / record["filename"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        image = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(src)
        if record.get("width") and record.get("height"):
            expected = (int(record["width"]), int(record["height"]))
            if (image.shape[1], image.shape[0]) != expected:
                raise RuntimeError(
                    f"{src} shape {(image.shape[1], image.shape[0])} does not match "
                    f"sample_data {expected}"
                )
        cv2.imwrite(str(dst), image, [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)])
        written_paths.append(dst)
    return written_paths


def load_render_summaries(render_root: Path, cameras: list[str]) -> dict[str, dict[str, Any]]:
    summaries = {}
    for camera in cameras:
        summary_path = render_root / camera / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(summary_path)
        summaries[camera] = load_json(summary_path)
    return summaries


def collect_camera_bboxes(
    summaries: dict[str, dict[str, Any]],
    frame_idx: int,
    insertion_index: int,
    min_bbox_area: float,
) -> dict[str, dict[str, Any]]:
    camera_bboxes: dict[str, dict[str, Any]] = {}
    for camera, summary in summaries.items():
        per_frame = {int(item["frame"]): item for item in summary["render"]["per_frame"]}
        render_record = per_frame.get(frame_idx)
        if render_record is None:
            continue
        best_bbox = None
        for bbox in render_record.get("bboxes", []):
            if int(bbox["insertion_index"]) != insertion_index:
                continue
            area = float(bbox.get("bbox_visible_area_estimate", bbox.get("bbox_area", 0.0)))
            if area < min_bbox_area:
                continue
            best_area = float(best_bbox.get("bbox_visible_area_estimate", best_bbox.get("bbox_area", 0.0))) if best_bbox is not None else -1.0
            if best_bbox is None or area > best_area:
                best_bbox = bbox
        if best_bbox is not None:
            camera_bboxes[camera] = {
                "bbox_2d": [float(v) for v in best_bbox["bbox_2d"]],
                "bbox_area": float(best_bbox["bbox_area"]),
                "bbox_visible_area_estimate": float(best_bbox.get("bbox_visible_area_estimate", best_bbox["bbox_area"])),
                "visible_ratio_estimate": float(best_bbox.get("visible_ratio_estimate", 1.0)),
                "front_occlusion_ratio": float(best_bbox.get("front_occlusion_ratio", 0.0)),
            }
    return camera_bboxes


def build_synthetic_annotations(
    render_root: Path,
    summaries: dict[str, dict[str, Any]],
    samples: list[dict[str, Any]],
    sample_data_by_camera: dict[str, list[dict[str, Any]]],
    categories: list[dict[str, Any]],
    attributes: list[dict[str, Any]],
    min_bbox_area: float,
    annotation_source: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]]]:
    reference_summary = summaries[next(iter(summaries))]
    placements = reference_summary["placements"]
    sample_by_token = {item["token"]: item for item in samples}
    reference_camera = next(iter(sample_data_by_camera))
    sample_data_by_frame = {
        idx: item for idx, item in enumerate(sample_data_by_camera[reference_camera])
    }

    category_by_name = {item["name"]: item for item in categories}
    category_token = category_by_name.get("vehicle.construction", category_by_name["vehicle.truck"])[
        "token"
    ]
    attribute_by_name = {item["name"]: item for item in attributes}
    parked_attr = attribute_by_name.get("vehicle.parked", attributes[0])["token"]

    dataset_id = render_root.name
    synthetic_instances = []
    annotations_by_instance: dict[int, list[dict[str, Any]]] = {}
    annotations_by_sample: dict[str, list[str]] = {sample["token"]: [] for sample in samples}

    for placement in placements:
        insertion_index = int(placement["insertion_index"])
        instance_token = make_token("synthetic_instance", dataset_id, insertion_index)
        synthetic_instances.append(
            {
                "token": instance_token,
                "category_token": category_token,
                "nbr_annotations": 0,
                "first_annotation_token": "",
                "last_annotation_token": "",
                "asset_id": placement["asset"]["asset_id"],
                "synthetic": True,
            }
        )
        annotations_by_instance[insertion_index] = []

    for frame_idx, sample_data in sample_data_by_frame.items():
        sample_token = sample_data["sample_token"]
        for placement in placements:
            insertion_index = int(placement["insertion_index"])
            camera_bboxes = collect_camera_bboxes(summaries, frame_idx, insertion_index, min_bbox_area)
            if not camera_bboxes:
                continue
            max_area = max(item.get("bbox_visible_area_estimate", item["bbox_area"]) for item in camera_bboxes.values())
            max_visible_ratio = max(item.get("visible_ratio_estimate", 1.0) for item in camera_bboxes.values())
            box_size_lwh = placement.get("effective_box_size_lwh", placement["box_size_lwh"])
            instance_token = make_token("synthetic_instance", dataset_id, insertion_index)
            ann_token = make_token("synthetic_annotation", dataset_id, insertion_index, frame_idx)
            ann = {
                "token": ann_token,
                "sample_token": sample_token,
                "instance_token": instance_token,
                "visibility_token": visibility_for_ratio(max_visible_ratio),
                "attribute_tokens": [parked_attr],
                "translation": [float(v) for v in placement["center_world"]],
                "size": [float(box_size_lwh[1]), float(box_size_lwh[0]), float(box_size_lwh[2])],
                "rotation": yaw_to_quat_wxyz(float(placement["yaw_world_deg"])),
                "prev": "",
                "next": "",
                "num_lidar_pts": 0,
                "num_radar_pts": 0,
                "synthetic": True,
                "asset_id": placement["asset"]["asset_id"],
                "source": annotation_source,
                "camera_bboxes_2d": camera_bboxes,
                "visible_bbox_area_estimate": float(max_area),
                "visible_ratio_estimate": float(max_visible_ratio),
            }
            annotations_by_instance[insertion_index].append(ann)
            annotations_by_sample[sample_token].append(ann_token)

    synthetic_annotations = []
    for placement in placements:
        insertion_index = int(placement["insertion_index"])
        records = annotations_by_instance[insertion_index]
        records.sort(key=lambda item: sample_by_token[item["sample_token"]]["timestamp"])
        for idx, ann in enumerate(records):
            ann["prev"] = records[idx - 1]["token"] if idx > 0 else ""
            ann["next"] = records[idx + 1]["token"] if idx + 1 < len(records) else ""
        instance_token = make_token("synthetic_instance", dataset_id, insertion_index)
        for instance_record in synthetic_instances:
            if instance_record["token"] == instance_token:
                instance_record["nbr_annotations"] = len(records)
                instance_record["first_annotation_token"] = records[0]["token"] if records else ""
                instance_record["last_annotation_token"] = records[-1]["token"] if records else ""
        synthetic_annotations.extend(records)

    return synthetic_instances, synthetic_annotations, annotations_by_sample


def write_preview_assets(
    out_dir: Path,
    render_root: Path,
    cameras: list[str],
    images_by_camera: dict[str, list[Path]],
    fps: float,
    preview_label: str,
) -> dict[str, Any]:
    preview_dir = out_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    videos: dict[str, Any] = {"camera_samples": {}, "source_videos": {}}

    for camera in cameras:
        sample_video = preview_dir / f"{camera.lower()}_samples_{preview_label}.mp4"
        make_video_from_files(images_by_camera[camera], sample_video, fps)
        videos["camera_samples"][camera] = str(sample_video)

        for name in [
            "insert_render_affine.mp4",
            "comparison_affine.mp4",
            "composite_bbox.mp4",
            "comparison.mp4",
            "original_with_inserted_asset_vehicle_affine.mp4",
            "original_with_inserted_asset_vehicle_affine_bbox.mp4",
        ]:
            src = render_root / camera / "videos" / name
            if src.exists():
                dst = preview_dir / f"{camera.lower()}_{name}"
                shutil.copy2(src, dst)
                videos["source_videos"].setdefault(name, {})[camera] = str(dst)

    grid_order = [camera for camera in DEFAULT_GRID_ORDER if camera in cameras]
    if set(grid_order) != set(cameras):
        grid_order = cameras
    grid_video = preview_dir / f"multicam_samples_{preview_label}_grid.mp4"
    make_multicam_grid_video(images_by_camera, grid_order, grid_video, fps)
    if grid_video.exists():
        videos["multicam_grid"] = str(grid_video)
        videos["multicam_grid_order"] = grid_order
    return videos


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    source_root = args.source_root.expanduser().resolve()
    render_root = args.render_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    dataset_title = args.dataset_title or out_dir.name
    image_description = args.image_description or default_image_description(args.image_subdir)
    annotation_source = args.annotation_source or default_annotation_source(args.image_subdir)
    preview_label = args.preview_label or default_preview_label(args.image_subdir)
    meta_dir = source_root / "v1.0-trainval"
    out_meta = out_dir / "v1.0-trainval"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_meta.mkdir(parents=True, exist_ok=True)

    sensors = {item["token"]: item for item in load_json(meta_dir / "sensor.json")}
    calibrated = {item["token"]: item for item in load_json(meta_dir / "calibrated_sensor.json")}
    sample_data_all = load_json(meta_dir / "sample_data.json")
    sample_all = load_json(meta_dir / "sample.json")
    summaries = load_render_summaries(render_root, args.cameras)

    sample_data_by_camera: dict[str, list[dict[str, Any]]] = {}
    images_by_camera: dict[str, list[Path]] = {}
    for camera in args.cameras:
        camera_records = sorted_keyframe_sample_data(sample_data_all, sensors, calibrated, camera)
        if not camera_records:
            raise RuntimeError(f"No keyframe sample_data found for {camera}")
        sample_data_by_camera[camera] = camera_records
        images_by_camera[camera] = copy_rendered_camera_images(
            camera,
            camera_records,
            render_root,
            args.image_subdir,
            out_dir,
            args.jpg_quality,
        )

    reference_camera = args.cameras[0]
    num_keyframes = len(sample_data_by_camera[reference_camera])
    for camera, records in sample_data_by_camera.items():
        if len(records) != num_keyframes:
            raise RuntimeError(f"{camera} has {len(records)} keyframes, expected {num_keyframes}")
        for index, record in enumerate(records):
            reference_record = sample_data_by_camera[reference_camera][index]
            if record["sample_token"] != reference_record["sample_token"]:
                raise RuntimeError(
                    f"{camera} frame {index} sample token {record['sample_token']} does not match "
                    f"{reference_camera} sample token {reference_record['sample_token']}"
                )

    kept_sample_tokens = {
        record["sample_token"] for records in sample_data_by_camera.values() for record in records
    }
    kept_sd_tokens = {record["token"] for records in sample_data_by_camera.values() for record in records}
    kept_calibrated_tokens = {
        record["calibrated_sensor_token"]
        for records in sample_data_by_camera.values()
        for record in records
    }
    kept_sensor_tokens = {calibrated[token]["sensor_token"] for token in kept_calibrated_tokens}
    kept_ego_pose_tokens = {
        record["ego_pose_token"] for records in sample_data_by_camera.values() for record in records
    }

    filtered_sample_data = []
    for camera in args.cameras:
        records = sample_data_by_camera[camera]
        for idx, record in enumerate(records):
            new_record = dict(record)
            new_record["prev"] = records[idx - 1]["token"] if idx > 0 else ""
            new_record["next"] = records[idx + 1]["token"] if idx + 1 < len(records) else ""
            filtered_sample_data.append(new_record)
    filtered_sample_data.sort(key=lambda item: (item["sample_token"], item["timestamp"]))

    samples = [dict(item) for item in sample_all if item["token"] in kept_sample_tokens]
    samples.sort(key=lambda item: item["timestamp"])
    sample_by_token = {item["token"]: item for item in samples}
    annotations_by_sample = {sample["token"]: list(sample.get("anns", [])) for sample in samples}

    original_annotations = []
    original_instances = []
    if not args.drop_original_annotations:
        original_annotations = [
            dict(item)
            for item in load_json(meta_dir / "sample_annotation.json")
            if item["sample_token"] in kept_sample_tokens
        ]
        original_instance_tokens = {item["instance_token"] for item in original_annotations}
        original_instances = [
            dict(item)
            for item in load_json(meta_dir / "instance.json")
            if item["token"] in original_instance_tokens
        ]
    else:
        for sample in samples:
            annotations_by_sample[sample["token"]] = []

    categories = load_json(meta_dir / "category.json")
    attributes = load_json(meta_dir / "attribute.json")
    synthetic_instances, synthetic_annotations, synthetic_by_sample = build_synthetic_annotations(
        render_root,
        summaries,
        samples,
        sample_data_by_camera,
        categories,
        attributes,
        args.annotation_min_bbox_area,
        annotation_source,
    )
    for sample_token, ann_tokens in synthetic_by_sample.items():
        annotations_by_sample.setdefault(sample_token, []).extend(ann_tokens)

    for sample in samples:
        sample["anns"] = annotations_by_sample[sample["token"]]

    generated = {
        "sample": samples,
        "sample_data": filtered_sample_data,
        "sample_annotation": original_annotations + synthetic_annotations,
        "instance": original_instances + synthetic_instances,
        "ego_pose": [
            item for item in load_json(meta_dir / "ego_pose.json") if item["token"] in kept_ego_pose_tokens
        ],
        "calibrated_sensor": [
            item
            for item in load_json(meta_dir / "calibrated_sensor.json")
            if item["token"] in kept_calibrated_tokens
        ],
        "sensor": [item for item in load_json(meta_dir / "sensor.json") if item["token"] in kept_sensor_tokens],
    }

    for json_path in sorted(meta_dir.glob("*.json")):
        name = json_path.stem
        if name not in generated:
            generated[name] = load_json(json_path)
    for name, data in generated.items():
        write_json(out_meta / f"{name}.json", data)

    if not args.skip_render_summaries:
        render_summary_dir = out_dir / "render_summaries"
        render_summary_dir.mkdir(parents=True, exist_ok=True)
        for camera, summary in summaries.items():
            write_json(render_summary_dir / f"{camera}.json", summary)

    if args.skip_preview_assets:
        preview_videos = {}
    else:
        preview_videos = write_preview_assets(out_dir, render_root, args.cameras, images_by_camera, args.fps, preview_label)

    synthetic_annotation_counts_by_instance = {
        instance["asset_id"]: instance["nbr_annotations"] for instance in synthetic_instances
    }
    reference_render_summary = summaries[reference_camera]
    generation_summary = {
        "out_dir": str(out_dir),
        "source_root": str(source_root),
        "render_root": str(render_root),
        "image_source": args.image_subdir,
        "image_description": image_description,
        "annotation_source": annotation_source,
        "seed": reference_render_summary.get("seed"),
        "insert_render_mode": reference_render_summary.get("insert_render_mode"),
        "original_vehicle_occlusion_mode": reference_render_summary.get("render", {}).get(
            "original_vehicle_occlusion_mode",
            reference_render_summary.get("constraints", {}).get("original_vehicle_occlusion_mode"),
        ),
        "original_vehicle_mask_index": reference_render_summary.get("render", {}).get("original_vehicle_mask_index"),
        "render_summary_seeds_by_camera": {
            camera: summaries[camera].get("seed") for camera in args.cameras
        },
        "asset_manifest": reference_render_summary.get("asset_manifest"),
        "asset_ids": list(reference_render_summary.get("asset_ids", [])),
        "num_insertions": len(reference_render_summary.get("placements", [])),
        "placement_camera": reference_render_summary.get("camera"),
        "placement_policy": reference_render_summary.get("placement_policy"),
        "placement_attempts": reference_render_summary.get("placement_attempts"),
        "placements": reference_render_summary.get("placements", []),
        "constraints": reference_render_summary.get("constraints", {}),
        "cameras": args.cameras,
        "num_keyframes": num_keyframes,
        "sample_count": len(samples),
        "sample_data_count": len(filtered_sample_data),
        "kept_sample_data_tokens": len(kept_sd_tokens),
        "original_annotation_count": len(original_annotations),
        "synthetic_annotation_count": len(synthetic_annotations),
        "synthetic_annotation_counts_by_asset": synthetic_annotation_counts_by_instance,
        "synthetic_instances": synthetic_instances,
        "drop_original_annotations": bool(args.drop_original_annotations),
        "annotation_min_bbox_area": float(args.annotation_min_bbox_area),
        "preview_assets_generated": not bool(args.skip_preview_assets),
        "render_summaries_generated": not bool(args.skip_render_summaries),
        "preview_videos": preview_videos,
    }
    write_json(out_dir / "generation_summary.json", generation_summary)

    if not args.skip_readme:
        readme = f"""# {dataset_title}

六相机 camera-only nuScenes-style 随机插入数据集。

- 输入渲染目录：`{render_root}`
- 图像来源：每个相机的 `{args.image_subdir}`，也就是{image_description}
- 相机：{', '.join(args.cameras)}
- Keyframe：{num_keyframes} 帧
- `sample_data.json`：仅保留六路相机 keyframe，共 {len(filtered_sample_data)} 条
- Synthetic annotation：{len(synthetic_annotations)} 条，按任一相机可见 bbox 面积估计 >= {args.annotation_min_bbox_area:g} 判断可见
- Original annotation：{len(original_annotations)} 条
- Synthetic annotation source：`{annotation_source}`

主要检查入口：

- `samples/CAM_*/*.jpg`：最终数据集图像
- `preview/multicam_samples_{preview_label}_grid.mp4`：六相机最终图像总览
- `preview/*_samples_{preview_label}.mp4`：每个相机的最终图像视频
- `render_summaries/CAM_*.json`：每个相机渲染和 bbox 记录
"""
        (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return generation_summary


def main() -> None:
    args = parse_args()
    summary = build_dataset(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
