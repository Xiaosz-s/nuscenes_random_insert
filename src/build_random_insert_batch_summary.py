#!/usr/bin/env python3
"""Build a summary for a batch of random-insert samples."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--insertion-mode", choices=("fixed", "random_range"), default=None)
    parser.add_argument("--num-insertions", type=int, default=None)
    parser.add_argument("--min-insertions", type=int, default=None)
    parser.add_argument("--max-insertions", type=int, default=None)
    parser.add_argument("--summary-name", default="batch_summary.json")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def sample_index_from_name(name: str) -> int:
    prefix = "sample_"
    if not name.startswith(prefix):
        raise ValueError(f"Unsupported sample directory name: {name}")
    return int(name[len(prefix) :])


def discover_sample_dirs(batch_root: Path, batch_size: int | None) -> list[Path]:
    if batch_size is not None:
        sample_dirs = [batch_root / f"sample_{index:03d}" for index in range(batch_size)]
    else:
        sample_dirs = sorted(
            path
            for path in batch_root.iterdir()
            if path.is_dir() and path.name.startswith("sample_")
        )
    missing = [path for path in sample_dirs if not path.is_dir()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing expected sample directories: {missing_text}")
    if not sample_dirs:
        raise RuntimeError(f"No sample_* directories found in {batch_root}")
    return sample_dirs


def insertion_overview(placements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    overview = []
    for placement in placements:
        center = placement.get("center_world")
        center_world = None
        if isinstance(center, list):
            center_world = [round(float(value), 6) for value in center]
        yaw_world_deg = placement.get("yaw_world_deg")
        overview.append(
            {
                "insertion_index": int(placement.get("insertion_index", len(overview))),
                "asset_id": placement.get("asset", {}).get("asset_id"),
                "center_world": center_world,
                "yaw_world_deg": None if yaw_world_deg is None else float(yaw_world_deg),
            }
        )
    return overview


def build_sample_record(sample_dir: Path, base_seed: int | None) -> dict[str, Any]:
    dataset_dir = sample_dir / "dataset"
    render_dir = sample_dir / "render"
    generation_summary_path = dataset_dir / "generation_summary.json"
    render_summary_path = dataset_dir / "render_summaries" / "CAM_FRONT.json"

    if not generation_summary_path.is_file():
        raise FileNotFoundError(generation_summary_path)

    generation_summary = load_json(generation_summary_path)
    front_summary = load_json(render_summary_path) if render_summary_path.is_file() else {}
    placements = list(front_summary.get("placements") or generation_summary.get("placements") or [])

    sample_index = sample_index_from_name(sample_dir.name)
    seed = generation_summary.get("seed")
    expected_seed = None if base_seed is None else base_seed + sample_index

    asset_ids = list(generation_summary.get("asset_ids", []))
    if not asset_ids:
        asset_ids = [
            asset_id
            for asset_id in (
                placement.get("asset", {}).get("asset_id")
                for placement in placements
            )
            if asset_id
        ]

    return {
        "sample_id": sample_dir.name,
        "sample_index": sample_index,
        "seed": seed,
        "expected_seed": expected_seed,
        "matches_expected_seed": None
        if expected_seed is None or seed is None
        else int(seed) == int(expected_seed),
        "render_dir": str(render_dir.resolve()),
        "dataset_dir": str(dataset_dir.resolve()),
        "generation_summary_path": str(generation_summary_path.resolve()),
        "asset_manifest": generation_summary.get("asset_manifest"),
        "asset_ids": asset_ids,
        "num_insertions": generation_summary.get("num_insertions", len(asset_ids)),
        "sample_count": generation_summary.get("sample_count"),
        "sample_data_count": generation_summary.get("sample_data_count"),
        "synthetic_annotation_count": generation_summary.get("synthetic_annotation_count"),
        "placements": insertion_overview(placements),
    }


def main() -> None:
    args = parse_args()
    batch_root = args.batch_root.expanduser().resolve()
    if not batch_root.is_dir():
        raise FileNotFoundError(batch_root)

    sample_dirs = discover_sample_dirs(batch_root, args.batch_size)
    samples = [build_sample_record(sample_dir, args.base_seed) for sample_dir in sample_dirs]

    unique_asset_ids = sorted({asset_id for sample in samples for asset_id in sample["asset_ids"]})
    synthetic_annotation_count_total = sum(
        int(sample["synthetic_annotation_count"] or 0) for sample in samples
    )
    batch_summary = {
        "batch_root": str(batch_root),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "batch_size": len(samples),
        "requested_batch_size": args.batch_size,
        "base_seed": args.base_seed,
        "manifest": (
            str(args.manifest.expanduser().resolve())
            if args.manifest is not None
            else (samples[0].get("asset_manifest") if samples else None)
        ),
        "insertion_mode": args.insertion_mode,
        "num_insertions_requested": args.num_insertions,
        "min_insertions_requested": args.min_insertions,
        "max_insertions_requested": args.max_insertions,
        "sample_ids": [sample["sample_id"] for sample in samples],
        "all_samples_match_expected_seed": (
            None
            if args.base_seed is None
            else all(sample["matches_expected_seed"] is True for sample in samples)
        ),
        "synthetic_annotation_count_total": synthetic_annotation_count_total,
        "unique_asset_ids": unique_asset_ids,
        "samples": samples,
    }
    output_path = batch_root / args.summary_name
    write_json(output_path, batch_summary)
    print(json.dumps(batch_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
