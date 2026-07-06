#!/usr/bin/env python3
"""Merge multiple random-insert sample datasets into one nuScenes-style dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any


STATIC_COPY_TABLES = [
    "attribute",
    "category",
    "visibility",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--image-transfer-mode",
        choices=("auto", "copy", "hardlink", "symlink"),
        default="auto",
        help="How to place image files into the merged dataset.",
    )
    parser.add_argument("--merge-id", default=None, help="Stable id used when regenerating tokens.")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def make_token(prefix: str, *parts: object) -> str:
    raw = "::".join([prefix, *[str(part) for part in parts]])
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def discover_sample_ids(batch_root: Path) -> list[str]:
    batch_summary_path = batch_root / "batch_summary.json"
    if batch_summary_path.is_file():
        batch_summary = load_json(batch_summary_path)
        sample_ids = list(batch_summary.get("sample_ids", []))
        if sample_ids:
            return sample_ids
    return sorted(
        path.name
        for path in batch_root.iterdir()
        if path.is_dir() and path.name.startswith("sample_")
    )


def transfer_file(src: Path, dst: Path, mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"
    if mode == "hardlink":
        os.link(src, dst)
        return "hardlink"
    if mode == "symlink":
        target = os.path.relpath(src, start=dst.parent)
        os.symlink(target, dst)
        return "symlink"
    if mode == "auto":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy"
    raise ValueError(f"Unsupported image transfer mode: {mode}")


def load_dataset_meta(dataset_dir: Path) -> dict[str, Any]:
    meta_dir = dataset_dir / "v1.0-trainval"
    return {
        name: load_json(meta_dir / f"{name}.json")
        for name in [
            "attribute",
            "calibrated_sensor",
            "category",
            "ego_pose",
            "instance",
            "log",
            "map",
            "sample",
            "sample_annotation",
            "sample_data",
            "scene",
            "sensor",
            "visibility",
        ]
    }


def build_shared_mappings(reference_meta: dict[str, Any], merge_id: str) -> tuple[dict[str, dict[str, str]], dict[str, list[dict[str, Any]]]]:
    mappings: dict[str, dict[str, str]] = {
        "sensor": {},
        "calibrated_sensor": {},
        "log": {},
        "map": {},
    }
    rewritten: dict[str, list[dict[str, Any]]] = {}

    sensors = []
    for record in reference_meta["sensor"]:
        new_record = dict(record)
        new_record["token"] = make_token("merged_sensor", merge_id, record["token"])
        mappings["sensor"][record["token"]] = new_record["token"]
        sensors.append(new_record)
    rewritten["sensor"] = sensors

    calibrated = []
    for record in reference_meta["calibrated_sensor"]:
        new_record = dict(record)
        new_record["token"] = make_token("merged_calibrated_sensor", merge_id, record["token"])
        new_record["sensor_token"] = mappings["sensor"][record["sensor_token"]]
        mappings["calibrated_sensor"][record["token"]] = new_record["token"]
        calibrated.append(new_record)
    rewritten["calibrated_sensor"] = calibrated

    logs = []
    for record in reference_meta["log"]:
        new_record = dict(record)
        new_record["token"] = make_token("merged_log", merge_id, record["token"])
        mappings["log"][record["token"]] = new_record["token"]
        logs.append(new_record)
    rewritten["log"] = logs

    maps = []
    for record in reference_meta["map"]:
        new_record = dict(record)
        new_record["token"] = make_token("merged_map", merge_id, record["token"])
        new_record["log_tokens"] = [mappings["log"][token] for token in record.get("log_tokens", [])]
        mappings["map"][record["token"]] = new_record["token"]
        maps.append(new_record)
    rewritten["map"] = maps

    return mappings, rewritten


def remap_optional_token(token: str, mapping: dict[str, str]) -> str:
    if not token:
        return ""
    return mapping[token]


def merge_dataset_variant(
    sample_id: str,
    dataset_dir: Path,
    out_dir: Path,
    merge_id: str,
    shared_mappings: dict[str, dict[str, str]],
    transfer_mode: str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    meta = load_dataset_meta(dataset_dir)
    generation_summary = load_json(dataset_dir / "generation_summary.json")

    scene_token_map = {
        record["token"]: make_token("merged_scene", merge_id, sample_id, record["token"])
        for record in meta["scene"]
    }
    sample_token_map = {
        record["token"]: make_token("merged_sample", merge_id, sample_id, record["token"])
        for record in meta["sample"]
    }
    sample_data_token_map = {
        record["token"]: make_token("merged_sample_data", merge_id, sample_id, record["token"])
        for record in meta["sample_data"]
    }
    ego_pose_token_map = {
        record["token"]: make_token("merged_ego_pose", merge_id, sample_id, record["token"])
        for record in meta["ego_pose"]
    }
    instance_token_map = {
        record["token"]: make_token("merged_instance", merge_id, sample_id, record["token"])
        for record in meta["instance"]
    }
    annotation_token_map = {
        record["token"]: make_token("merged_sample_annotation", merge_id, sample_id, record["token"])
        for record in meta["sample_annotation"]
    }

    transfer_stats: dict[str, int] = {"copy": 0, "hardlink": 0, "symlink": 0}
    merged: dict[str, list[dict[str, Any]]] = {
        "scene": [],
        "sample": [],
        "sample_data": [],
        "ego_pose": [],
        "instance": [],
        "sample_annotation": [],
    }

    for record in meta["scene"]:
        new_record = dict(record)
        new_record["token"] = scene_token_map[record["token"]]
        new_record["log_token"] = shared_mappings["log"][record["log_token"]]
        new_record["first_sample_token"] = sample_token_map[record["first_sample_token"]]
        new_record["last_sample_token"] = sample_token_map[record["last_sample_token"]]
        new_record["name"] = f"{record['name']}-{sample_id}"
        if record.get("description"):
            new_record["description"] = f"{record['description']} | variant={sample_id}"
        merged["scene"].append(new_record)

    for record in meta["sample"]:
        new_record = dict(record)
        new_record["token"] = sample_token_map[record["token"]]
        new_record["scene_token"] = scene_token_map[record["scene_token"]]
        new_record["prev"] = remap_optional_token(record.get("prev", ""), sample_token_map)
        new_record["next"] = remap_optional_token(record.get("next", ""), sample_token_map)
        new_record["anns"] = [annotation_token_map[token] for token in record.get("anns", [])]
        merged["sample"].append(new_record)

    for record in meta["ego_pose"]:
        new_record = dict(record)
        new_record["token"] = ego_pose_token_map[record["token"]]
        merged["ego_pose"].append(new_record)

    for record in meta["sample_data"]:
        new_record = dict(record)
        original_filename = Path(record["filename"])
        camera = original_filename.parent.name
        new_basename = f"{sample_id}__{original_filename.name}"
        new_filename = Path("samples") / camera / new_basename
        src_path = dataset_dir / record["filename"]
        dst_path = out_dir / new_filename
        transfer_result = transfer_file(src_path, dst_path, transfer_mode)
        transfer_stats[transfer_result] += 1

        new_record["token"] = sample_data_token_map[record["token"]]
        new_record["sample_token"] = sample_token_map[record["sample_token"]]
        new_record["ego_pose_token"] = ego_pose_token_map[record["ego_pose_token"]]
        new_record["calibrated_sensor_token"] = shared_mappings["calibrated_sensor"][record["calibrated_sensor_token"]]
        new_record["prev"] = remap_optional_token(record.get("prev", ""), sample_data_token_map)
        new_record["next"] = remap_optional_token(record.get("next", ""), sample_data_token_map)
        new_record["filename"] = str(new_filename)
        merged["sample_data"].append(new_record)

    for record in meta["instance"]:
        new_record = dict(record)
        new_record["token"] = instance_token_map[record["token"]]
        new_record["first_annotation_token"] = remap_optional_token(
            record.get("first_annotation_token", ""), annotation_token_map
        )
        new_record["last_annotation_token"] = remap_optional_token(
            record.get("last_annotation_token", ""), annotation_token_map
        )
        merged["instance"].append(new_record)

    for record in meta["sample_annotation"]:
        new_record = dict(record)
        new_record["token"] = annotation_token_map[record["token"]]
        new_record["sample_token"] = sample_token_map[record["sample_token"]]
        new_record["instance_token"] = instance_token_map[record["instance_token"]]
        new_record["prev"] = remap_optional_token(record.get("prev", ""), annotation_token_map)
        new_record["next"] = remap_optional_token(record.get("next", ""), annotation_token_map)
        merged["sample_annotation"].append(new_record)

    variant_summary = {
        "sample_id": sample_id,
        "source_dataset_dir": str(dataset_dir.resolve()),
        "seed": generation_summary.get("seed"),
        "num_insertions": generation_summary.get("num_insertions"),
        "asset_ids": generation_summary.get("asset_ids", []),
        "scene_names": [record["name"] for record in merged["scene"]],
        "sample_count": len(merged["sample"]),
        "sample_data_count": len(merged["sample_data"]),
        "sample_annotation_count": len(merged["sample_annotation"]),
        "instance_count": len(merged["instance"]),
        "filename_prefix": f"{sample_id}__",
        "image_transfer_counts": transfer_stats,
    }
    return merged, variant_summary


def main() -> None:
    args = parse_args()
    batch_root = args.batch_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    merge_id = args.merge_id or out_dir.name

    sample_ids = discover_sample_ids(batch_root)
    if not sample_ids:
        raise RuntimeError(f"No sample_* datasets found in {batch_root}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "v1.0-trainval").mkdir(parents=True, exist_ok=True)

    first_dataset_dir = batch_root / sample_ids[0] / "dataset"
    reference_meta = load_dataset_meta(first_dataset_dir)
    shared_mappings, rewritten_shared = build_shared_mappings(reference_meta, merge_id)

    merged_tables: dict[str, list[dict[str, Any]]] = {
        "scene": [],
        "sample": [],
        "sample_data": [],
        "ego_pose": [],
        "instance": [],
        "sample_annotation": [],
    }
    variant_summaries = []
    aggregate_transfer_counts: dict[str, int] = {"copy": 0, "hardlink": 0, "symlink": 0}

    for sample_id in sample_ids:
        dataset_dir = batch_root / sample_id / "dataset"
        if not dataset_dir.is_dir():
            raise FileNotFoundError(dataset_dir)
        merged_variant, variant_summary = merge_dataset_variant(
            sample_id=sample_id,
            dataset_dir=dataset_dir,
            out_dir=out_dir,
            merge_id=merge_id,
            shared_mappings=shared_mappings,
            transfer_mode=args.image_transfer_mode,
        )
        for key, records in merged_variant.items():
            merged_tables[key].extend(records)
        for mode, count in variant_summary["image_transfer_counts"].items():
            aggregate_transfer_counts[mode] += int(count)
        variant_summaries.append(variant_summary)

    meta_out_dir = out_dir / "v1.0-trainval"
    for table_name in STATIC_COPY_TABLES:
        write_json(meta_out_dir / f"{table_name}.json", reference_meta[table_name])
    for table_name, records in rewritten_shared.items():
        write_json(meta_out_dir / f"{table_name}.json", records)
    for table_name, records in merged_tables.items():
        write_json(meta_out_dir / f"{table_name}.json", records)

    merge_summary = {
        "batch_root": str(batch_root),
        "out_dir": str(out_dir),
        "merge_id": merge_id,
        "num_variants": len(sample_ids),
        "sample_ids": sample_ids,
        "image_transfer_mode": args.image_transfer_mode,
        "image_transfer_counts": aggregate_transfer_counts,
        "filename_rule": "samples/CAM_*/{sample_id}__{original_basename}.jpg",
        "token_rule": "md5(table, merge_id, sample_id, original_token)",
        "counts": {
            "scene": len(merged_tables["scene"]),
            "sample": len(merged_tables["sample"]),
            "sample_data": len(merged_tables["sample_data"]),
            "sample_annotation": len(merged_tables["sample_annotation"]),
            "instance": len(merged_tables["instance"]),
            "ego_pose": len(merged_tables["ego_pose"]),
            "sensor": len(rewritten_shared["sensor"]),
            "calibrated_sensor": len(rewritten_shared["calibrated_sensor"]),
            "log": len(rewritten_shared["log"]),
            "map": len(rewritten_shared["map"]),
        },
        "variants": variant_summaries,
    }
    write_json(out_dir / "merge_summary.json", merge_summary)
    print(json.dumps(merge_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
