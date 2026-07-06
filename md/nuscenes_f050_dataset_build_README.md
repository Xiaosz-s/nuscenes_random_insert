# nuScenes F050 Dataset Build

## Data

- Canonical dataset root: `00_dataset/vehicle_asset_replay/nuscenes_f050/`.
- Source data and reusable generated datasets stay there, including `samples/`, `sweeps/`, `v1.0-trainval/`, `gs_para/`, `vehicle_assets/`, and `generated_datasets/`.
- The old path `vehicle_asset_replay/dataset/nuscenes_f050` is a symlink to the canonical dataset root.

## Source

- `src/` contains symlinks to the processing scripts stored beside the dataset.
- The script entities remain in the dataset root because their defaults assume colocated folders such as `gs_para/`, `vehicle_assets/`, and `nusences_generalization/`.

## Output

- Generated preview/render/evaluation outputs live in `output/`.
- The dataset-root `outputs` entry is a symlink to this folder for compatibility.

## Process

1. Extract or use the F050 nuScenes subset.
2. Select replacement targets and vehicle assets.
3. Render replacement or insertion previews/sequences.
4. Optionally apply affine/color correction and build derived insert datasets.

## Known Issues

- Some scripts still have colocated-data assumptions; this is why source files are indexed with symlinks instead of being physically moved.
- Historical summaries may contain old absolute paths.

## Conclusion

Reusable data remains under `00_dataset`, while generated visual outputs are now separated into this project `output/`.
