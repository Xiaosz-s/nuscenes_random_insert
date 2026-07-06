#!/usr/bin/env python3
"""Build SAM2 vehicle mask tracks associated with nuScenes instance tokens.

The script runs Grounding DINO + SAM2 on original gs_para RGB frames, matches
each SAM instance mask to projected nuScenes/gs_para vehicle boxes, and writes a
cache that render_gs_para_insert_multi_vehicle_sequence.py can use for
foreground occlusion when compositing inserted assets over the original RGB.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from render_gs_para_insert_multi_vehicle_sequence import (
    bbox_area_2d,
    bbox_intersection_area,
    bbox_iou,
    project_box_geometry,
)
from render_gs_para_replacement_preview import (
    CAMERA_NAME_TO_INDEX,
    DEFAULT_GS_PARA_DIR,
    load_instances,
    load_intrinsic,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_SAM2_PROJECT = WORKSPACE_ROOT / "SAM2"
DEFAULT_OUT_DIR = PROJECT_ROOT / "output/sam_vehicle_mask_tracks_f050"
DEFAULT_MODEL_ASSET_ROOT = WORKSPACE_ROOT / "00_dataset/model_assets/vehicle_mask_grounded_sam2"
DEFAULT_GROUNDING_MODEL = DEFAULT_MODEL_ASSET_ROOT / "checkpoints/grounding-dino-base"
DEFAULT_SAM2_CHECKPOINT = DEFAULT_MODEL_ASSET_ROOT / "checkpoints/sam2/sam2.1_hiera_large.pt"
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
    parser.add_argument("--gs-para-dir", type=Path, default=DEFAULT_GS_PARA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sam2-project", type=Path, default=DEFAULT_SAM2_PROJECT)
    parser.add_argument("--grounding-model", type=Path, default=DEFAULT_GROUNDING_MODEL)
    parser.add_argument("--grounding-local-files-only", action="store_true", default=True)
    parser.add_argument("--allow-grounding-download", dest="grounding_local_files_only", action="store_false")
    parser.add_argument("--sam2-checkpoint", type=Path, default=DEFAULT_SAM2_CHECKPOINT)
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--prompt", default="vehicle. car. suv. van. truck. bus.")
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.20)
    parser.add_argument("--nms-iou", type=float, default=0.60)
    parser.add_argument("--max-boxes", type=int, default=64)
    parser.add_argument("--min-mask-area", type=int, default=80)
    parser.add_argument("--mask-dilate", type=int, default=2)
    parser.add_argument("--min-projected-bbox-area", type=float, default=80.0)
    parser.add_argument("--min-match-score", type=float, default=0.18)
    parser.add_argument("--min-match-bbox-iou", type=float, default=0.05)
    parser.add_argument("--min-mask-box-coverage", type=float, default=0.25)
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS)
    parser.add_argument(
        "--frames",
        nargs="*",
        default=["0:40"],
        help="Frame ids or ranges. Examples: 0 1 2, 0:40, 0-39. Default builds the 40 keyframes.",
    )
    parser.add_argument("--max-frames-per-camera", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-debug-overlays", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_device(requested: str):
    import torch

    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA was requested but is unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(requested)


def add_sam2_to_path(sam2_project: Path) -> None:
    sam2_root = sam2_project.expanduser().resolve() / "third_party/sam2"
    if sam2_root.exists():
        sys.path.insert(0, str(sam2_root))


def resolve_model_asset_path(path: Path) -> Path:
    candidate = path.expanduser()
    if candidate.exists():
        return candidate.resolve()
    fallback = DEFAULT_MODEL_ASSET_ROOT / "checkpoints" / candidate.name
    if fallback.exists():
        return fallback.resolve()
    if candidate.name == "sam2.1_hiera_large.pt":
        fallback = DEFAULT_MODEL_ASSET_ROOT / "checkpoints/sam2/sam2.1_hiera_large.pt"
        if fallback.exists():
            return fallback.resolve()
    return candidate.resolve()


def parse_frame_specs(specs: list[str] | None, available: list[int]) -> list[int]:
    if not specs:
        return available
    selected: set[int] = set()
    for raw in specs:
        spec = str(raw).strip()
        if not spec:
            continue
        if ":" in spec:
            start_s, stop_s = spec.split(":", 1)
            start = int(start_s) if start_s else min(available)
            stop = int(stop_s) if stop_s else max(available) + 1
            selected.update(range(start, stop))
        elif "-" in spec:
            start_s, stop_s = spec.split("-", 1)
            start, stop = int(start_s), int(stop_s)
            selected.update(range(start, stop + 1))
        else:
            selected.add(int(spec))
    available_set = set(available)
    return [frame for frame in sorted(selected) if frame in available_set]


def available_frames_for_camera(gs_para_dir: Path, camera_index: int) -> list[int]:
    return sorted(
        int(path.stem.split("_")[0])
        for path in (gs_para_dir / "images").glob(f"*_{camera_index}.jpg")
    )


def box_iou_xyxy(box: list[float], boxes: list[list[float]]) -> list[float]:
    x1, y1, x2, y2 = box
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    out = []
    for bx1, by1, bx2, by2 in boxes:
        ix1, iy1 = max(x1, bx1), max(y1, by1)
        ix2, iy2 = min(x2, bx2), min(y2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        other = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area + other - inter
        out.append(0.0 if union <= 0 else inter / union)
    return out


def nms_xyxy(boxes: list[list[float]], scores: list[float], iou_thr: float) -> list[int]:
    order = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    keep: list[int] = []
    while order:
        cur = order.pop(0)
        keep.append(cur)
        if not order:
            break
        ious = box_iou_xyxy(boxes[cur], [boxes[i] for i in order])
        order = [idx for idx, iou in zip(order, ious, strict=False) if iou <= iou_thr]
    return keep


class GroundingDinoRunner:
    def __init__(self, args: argparse.Namespace, device: Any) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        model_path = str(resolve_model_asset_path(args.grounding_model))
        self.args = args
        self.device = device
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=args.grounding_local_files_only,
        )
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_path,
            local_files_only=args.grounding_local_files_only,
        ).to(device)
        self.model.eval()

    def detect(self, image: Any) -> list[dict[str, Any]]:
        import inspect
        import torch

        inputs = self.processor(images=image, text=self.args.prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)

        postprocess_kwargs = {
            "text_threshold": self.args.text_threshold,
            "target_sizes": [(image.height, image.width)],
        }
        postprocess_sig = inspect.signature(self.processor.post_process_grounded_object_detection)
        if "box_threshold" in postprocess_sig.parameters:
            postprocess_kwargs["box_threshold"] = self.args.box_threshold
        else:
            postprocess_kwargs["threshold"] = self.args.box_threshold

        result = self.processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs.get("input_ids"),
            **postprocess_kwargs,
        )[0]

        boxes = result["boxes"].detach().cpu().tolist()
        scores = result["scores"].detach().cpu().tolist()
        labels = result.get("labels", result.get("text_labels", ["vehicle"] * len(boxes)))
        if hasattr(labels, "detach"):
            labels = labels.detach().cpu().tolist()
        labels = [str(x) for x in labels]

        keep = nms_xyxy(boxes, scores, self.args.nms_iou)[: self.args.max_boxes]
        detections = []
        for rank, idx in enumerate(keep):
            x1, y1, x2, y2 = boxes[idx]
            x1 = max(0.0, min(float(x1), image.width - 1.0))
            x2 = max(0.0, min(float(x2), image.width - 1.0))
            y1 = max(0.0, min(float(y1), image.height - 1.0))
            y2 = max(0.0, min(float(y2), image.height - 1.0))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                {
                    "rank": rank,
                    "label": labels[idx] if idx < len(labels) else "vehicle",
                    "score": float(scores[idx]),
                    "box_xyxy": [x1, y1, x2, y2],
                }
            )
        return detections


class Sam2Runner:
    def __init__(self, args: argparse.Namespace, device: Any) -> None:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        sam2_model = build_sam2(
            args.sam2_config,
            str(resolve_model_asset_path(args.sam2_checkpoint)),
            device=device,
            apply_postprocessing=False,
        )
        self.predictor = SAM2ImagePredictor(sam2_model)

    def set_image(self, image_np: np.ndarray) -> None:
        self.predictor.set_image(image_np)

    def predict_for_box(self, box_xyxy: list[float]) -> tuple[np.ndarray, float]:
        box = np.asarray(box_xyxy, dtype=np.float32)
        try:
            masks, scores, _ = self.predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box,
                multimask_output=True,
            )
        except Exception:
            masks, scores, _ = self.predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box[None, :],
                multimask_output=True,
            )
        return normalize_sam_output(masks, scores)


def normalize_sam_output(masks: Any, scores: Any) -> tuple[np.ndarray, float]:
    masks_np = np.asarray(masks)
    scores_np = np.asarray(scores).reshape(-1)
    if masks_np.ndim == 4:
        masks_np = masks_np.reshape((-1,) + masks_np.shape[-2:])
    elif masks_np.ndim == 2:
        masks_np = masks_np[None, ...]
    elif masks_np.ndim != 3:
        raise RuntimeError(f"Unexpected SAM2 mask shape: {masks_np.shape}")
    if scores_np.size == 0:
        best_idx = 0
    else:
        best_idx = int(scores_np.argmax())
        best_idx = min(best_idx, masks_np.shape[0] - 1)
    best_score = float(scores_np[best_idx]) if scores_np.size else float("nan")
    return masks_np[best_idx].astype(bool), best_score


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool)
    kernel = np.ones((2 * int(radius) + 1, 2 * int(radius) + 1), dtype=np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)


def mask_bbox(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def mask_inside_bbox_ratio(mask: np.ndarray, bbox: list[float]) -> float:
    area = int(mask.sum())
    if area <= 0:
        return 0.0
    height, width = mask.shape[:2]
    x1 = max(0, int(math.floor(float(bbox[0]))))
    y1 = max(0, int(math.floor(float(bbox[1]))))
    x2 = min(width, int(math.ceil(float(bbox[2]))))
    y2 = min(height, int(math.ceil(float(bbox[3]))))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(mask[y1:y2, x1:x2].sum() / max(area, 1))


def bbox_mask_fill_ratio(mask: np.ndarray, bbox: list[float]) -> float:
    bbox_area = bbox_area_2d(bbox)
    if bbox_area <= 1e-9:
        return 0.0
    height, width = mask.shape[:2]
    x1 = max(0, int(math.floor(float(bbox[0]))))
    y1 = max(0, int(math.floor(float(bbox[1]))))
    x2 = min(width, int(math.ceil(float(bbox[2]))))
    y2 = min(height, int(math.ceil(float(bbox[3]))))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(mask[y1:y2, x1:x2].sum() / max(bbox_area, 1e-9))


def build_vehicle_annotations_by_frame(instances: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for key, item in instances.items():
        if not item["class_name"].startswith("vehicle"):
            continue
        annotations = item["frame_annotations"]
        for frame, obj_to_world, box_size in zip(
            annotations["frame_idx"],
            annotations["obj_to_world"],
            annotations["box_size"],
            strict=False,
        ):
            by_frame[int(frame)].append(
                {
                    "gs_instance_index": int(key),
                    "instance_token": item.get("id", str(key)),
                    "class_name": item["class_name"],
                    "obj_to_world": obj_to_world,
                    "box_size_lwh": box_size,
                }
            )
    return dict(by_frame)


def project_vehicle_records(
    frame_annotations: list[dict[str, Any]],
    world_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    width: int,
    height: int,
    min_projected_bbox_area: float,
) -> list[dict[str, Any]]:
    records = []
    for item in frame_annotations:
        geometry = project_box_geometry(
            np.asarray(item["obj_to_world"], dtype=np.float64),
            np.asarray(item["box_size_lwh"], dtype=np.float64),
            world_to_camera,
            intrinsic,
            width,
            height,
        )
        if geometry is None or float(geometry["bbox_area"]) < float(min_projected_bbox_area):
            continue
        records.append(
            {
                "gs_instance_index": int(item["gs_instance_index"]),
                "instance_token": item["instance_token"],
                "class_name": item["class_name"],
                "bbox": geometry["bbox"],
                "bbox_area": float(geometry["bbox_area"]),
                "depth_center_m": float(geometry["depth_center_m"]),
                "depth_min_m": float(geometry["depth_min_m"]),
                "depth_mean_m": float(geometry["depth_mean_m"]),
            }
        )
    return records


def match_masks_to_projected_vehicles(
    sam_instances: list[dict[str, Any]],
    projected: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    pairs = []
    for det_idx, det in enumerate(sam_instances):
        det_box = det["detection"]["box_xyxy"]
        for proj_idx, proj in enumerate(projected):
            projected_box = proj["bbox"]
            box_iou = bbox_iou(det_box, projected_box)
            box_intersection_ratio = bbox_intersection_area(det_box, projected_box) / max(
                min(bbox_area_2d(det_box), bbox_area_2d(projected_box)),
                1e-9,
            )
            mask_box_coverage = mask_inside_bbox_ratio(det["mask"], projected_box)
            box_mask_fill = bbox_mask_fill_ratio(det["mask"], projected_box)
            score = 0.55 * box_iou + 0.30 * mask_box_coverage + 0.10 * box_mask_fill + 0.05 * box_intersection_ratio
            if (
                score < float(args.min_match_score)
                and box_iou < float(args.min_match_bbox_iou)
                and mask_box_coverage < float(args.min_mask_box_coverage)
            ):
                continue
            pairs.append(
                {
                    "det_idx": det_idx,
                    "proj_idx": proj_idx,
                    "score": float(score),
                    "bbox_iou": float(box_iou),
                    "box_intersection_ratio": float(box_intersection_ratio),
                    "mask_box_coverage": float(mask_box_coverage),
                    "box_mask_fill_ratio": float(box_mask_fill),
                }
            )
    pairs.sort(key=lambda item: item["score"], reverse=True)

    used_dets: set[int] = set()
    used_proj: set[int] = set()
    matches = []
    for pair in pairs:
        if pair["det_idx"] in used_dets or pair["proj_idx"] in used_proj:
            continue
        used_dets.add(pair["det_idx"])
        used_proj.add(pair["proj_idx"])
        det = sam_instances[pair["det_idx"]]
        proj = projected[pair["proj_idx"]]
        matches.append(
            {
                "detection": det["detection"],
                "mask": det["mask"],
                "mask_area_px": int(det["mask"].sum()),
                "mask_bbox": det["mask_bbox"],
                "sam2_score": det["sam2_score"],
                "projected": proj,
                "match_score": pair["score"],
                "match_bbox_iou": pair["bbox_iou"],
                "match_box_intersection_ratio": pair["box_intersection_ratio"],
                "match_mask_box_coverage": pair["mask_box_coverage"],
                "match_box_mask_fill_ratio": pair["box_mask_fill_ratio"],
            }
        )
    return matches


def save_debug_overlay(
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    projected: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    out_path: Path,
) -> None:
    out = image_bgr.copy()
    for record in projected:
        x1, y1, x2, y2 = [int(round(v)) for v in record["bbox"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (80, 220, 255), 2)
        cv2.putText(
            out,
            f"gt {record['gs_instance_index']}",
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (80, 220, 255),
            1,
            cv2.LINE_AA,
        )
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["box_xyxy"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 180, 30), 1)
    for obs in observations:
        mask = cv2.imread(str(out_path.parent.parent / obs["mask_path"]), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        overlay = np.zeros_like(out)
        overlay[..., 2] = 255
        out[mask > 0] = (0.65 * out[mask > 0] + 0.35 * overlay[mask > 0]).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)


def build_camera_tracks(
    args: argparse.Namespace,
    camera: str,
    camera_index: int,
    frames: list[int],
    instances_by_frame: dict[int, list[dict[str, Any]]],
    grounding: GroundingDinoRunner,
    sam2: Sam2Runner,
) -> dict[str, Any]:
    from PIL import Image

    gs_para_dir = args.gs_para_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    camera_dir = out_dir / camera
    if camera_dir.exists() and args.overwrite:
        shutil.rmtree(camera_dir)
    camera_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = camera_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    intrinsic = load_intrinsic(gs_para_dir, camera_index)
    observations_by_frame: dict[str, list[dict[str, Any]]] = {}
    tracks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_detections = 0
    total_sam_masks = 0
    total_matches = 0

    for frame_order, frame in enumerate(frames):
        image_path = gs_para_dir / "images" / f"{frame:03d}_{camera_index}.jpg"
        image = Image.open(image_path).convert("RGB")
        image_np = np.asarray(image)
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        c2w = np.loadtxt(gs_para_dir / "extrinsics" / f"{frame:03d}_{camera_index}.txt", dtype=np.float64)
        projected = project_vehicle_records(
            instances_by_frame.get(frame, []),
            np.linalg.inv(c2w),
            intrinsic,
            image.width,
            image.height,
            args.min_projected_bbox_area,
        )

        detections = grounding.detect(image)
        total_detections += len(detections)
        sam_instances = []
        if detections and projected:
            sam2.set_image(image_np)
            for det in detections:
                mask, sam_score = sam2.predict_for_box(det["box_xyxy"])
                mask = dilate_mask(mask, int(args.mask_dilate))
                area = int(mask.sum())
                if area < int(args.min_mask_area):
                    continue
                mask_box = mask_bbox(mask)
                if mask_box is None:
                    continue
                sam_instances.append(
                    {
                        "detection": det,
                        "mask": mask,
                        "mask_area_px": area,
                        "mask_bbox": mask_box,
                        "sam2_score": sam_score,
                    }
                )
        total_sam_masks += len(sam_instances)

        matches = match_masks_to_projected_vehicles(sam_instances, projected, args)
        observations = []
        frame_mask_dir = masks_dir / f"{frame:03d}"
        frame_mask_dir.mkdir(parents=True, exist_ok=True)
        for match in matches:
            proj = match["projected"]
            instance_token = proj["instance_token"]
            mask_name = f"{instance_token}.png"
            mask_path = frame_mask_dir / mask_name
            cv2.imwrite(str(mask_path), match["mask"].astype(np.uint8) * 255)
            rel_mask_path = mask_path.relative_to(camera_dir).as_posix()
            observation = {
                "frame": int(frame),
                "camera": camera,
                "camera_index": int(camera_index),
                "instance_token": instance_token,
                "gs_instance_index": int(proj["gs_instance_index"]),
                "class_name": proj["class_name"],
                "mask_path": rel_mask_path,
                "mask_area_px": int(match["mask_area_px"]),
                "mask_bbox": [float(v) for v in match["mask_bbox"]],
                "projected_bbox": [float(v) for v in proj["bbox"]],
                "projected_bbox_area": float(proj["bbox_area"]),
                "depth_center_m": float(proj["depth_center_m"]),
                "depth_min_m": float(proj["depth_min_m"]),
                "depth_mean_m": float(proj["depth_mean_m"]),
                "sam_detection": match["detection"],
                "sam2_score": float(match["sam2_score"]),
                "match_score": float(match["match_score"]),
                "match_bbox_iou": float(match["match_bbox_iou"]),
                "match_box_intersection_ratio": float(match["match_box_intersection_ratio"]),
                "match_mask_box_coverage": float(match["match_mask_box_coverage"]),
                "match_box_mask_fill_ratio": float(match["match_box_mask_fill_ratio"]),
            }
            observations.append(observation)
            track_item = {
                "frame": int(frame),
                "camera": camera,
                "mask_path": rel_mask_path,
                "mask_area_px": int(match["mask_area_px"]),
                "depth_min_m": float(proj["depth_min_m"]),
                "projected_bbox": [float(v) for v in proj["bbox"]],
            }
            tracks[instance_token].append(track_item)

        total_matches += len(observations)
        observations_by_frame[str(frame)] = observations
        frame_debug = {
            "frame": int(frame),
            "image": str(image_path),
            "detections": detections,
            "projected_vehicle_count": len(projected),
            "sam_mask_count": len(sam_instances),
            "matched_observation_count": len(observations),
            "observations": observations,
        }
        debug_dir = camera_dir / "frame_debug"
        debug_dir.mkdir(exist_ok=True)
        (debug_dir / f"{frame:03d}.json").write_text(
            json.dumps(frame_debug, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if args.save_debug_overlays:
            save_debug_overlay(
                image_bgr,
                detections,
                projected,
                observations,
                camera_dir / "debug_overlays" / f"{frame:03d}.jpg",
            )
        print(
            f"{camera} [{frame_order + 1}/{len(frames)}] frame={frame:03d} "
            f"detections={len(detections)} sam_masks={len(sam_instances)} matches={len(observations)}"
        )

    camera_index_data = {
        "version": 1,
        "task": "sam_vehicle_mask_tracks",
        "gs_para_dir": str(gs_para_dir),
        "camera": camera,
        "camera_index": int(camera_index),
        "frames": observations_by_frame,
        "tracks": dict(tracks),
        "config": {
            "sam2_project": str(args.sam2_project.expanduser().resolve()),
            "grounding_model": str(resolve_model_asset_path(args.grounding_model)),
            "grounding_local_files_only": bool(args.grounding_local_files_only),
            "sam2_checkpoint": str(resolve_model_asset_path(args.sam2_checkpoint)),
            "sam2_config": args.sam2_config,
            "prompt": args.prompt,
            "box_threshold": float(args.box_threshold),
            "text_threshold": float(args.text_threshold),
            "nms_iou": float(args.nms_iou),
            "mask_dilate": int(args.mask_dilate),
            "min_mask_area": int(args.min_mask_area),
            "min_projected_bbox_area": float(args.min_projected_bbox_area),
            "min_match_score": float(args.min_match_score),
            "min_match_bbox_iou": float(args.min_match_bbox_iou),
            "min_mask_box_coverage": float(args.min_mask_box_coverage),
        },
        "counts": {
            "frames": len(frames),
            "detections": int(total_detections),
            "sam_masks": int(total_sam_masks),
            "matched_observations": int(total_matches),
            "tracks": len(tracks),
        },
    }
    (camera_dir / "index.json").write_text(
        json.dumps(camera_index_data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return camera_index_data


def main() -> None:
    args = parse_args()
    gs_para_dir = args.gs_para_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    add_sam2_to_path(args.sam2_project)
    device = resolve_device(args.device)
    instances, _ = load_instances(gs_para_dir)
    instances_by_frame = build_vehicle_annotations_by_frame(instances)

    grounding = GroundingDinoRunner(args, device)
    sam2 = Sam2Runner(args, device)

    camera_summaries = {}
    for camera in args.cameras:
        camera_index = CAMERA_NAME_TO_INDEX.get(camera)
        if camera_index is None:
            camera_index = int(camera)
            camera = next((name for name, idx in CAMERA_NAME_TO_INDEX.items() if idx == camera_index), str(camera_index))
        available = available_frames_for_camera(gs_para_dir, camera_index)
        frames = parse_frame_specs(args.frames, available)
        if args.max_frames_per_camera > 0:
            frames = frames[: int(args.max_frames_per_camera)]
        if not frames:
            raise RuntimeError(f"No frames selected for camera {camera}")
        camera_index_path = out_dir / camera / "index.json"
        if camera_index_path.exists() and not args.overwrite:
            print(f"{camera}: using existing {camera_index_path}")
            camera_summaries[camera] = json.loads(camera_index_path.read_text(encoding="utf-8"))
            continue
        camera_summaries[camera] = build_camera_tracks(
            args,
            camera,
            camera_index,
            frames,
            instances_by_frame,
            grounding,
            sam2,
        )

    root_summary = {
        "version": 1,
        "task": "sam_vehicle_mask_tracks_multicam",
        "gs_para_dir": str(gs_para_dir),
        "out_dir": str(out_dir),
        "cameras": list(camera_summaries),
        "camera_indexes": {camera: data["camera_index"] for camera, data in camera_summaries.items()},
        "counts_by_camera": {camera: data["counts"] for camera, data in camera_summaries.items()},
        "total_matched_observations": int(
            sum(data["counts"]["matched_observations"] for data in camera_summaries.values())
        ),
    }
    (out_dir / "index.json").write_text(
        json.dumps(root_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(root_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
