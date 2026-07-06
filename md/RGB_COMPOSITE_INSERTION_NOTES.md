# RGB composite vehicle insertion notes

This note records the rules for datasets that paste rendered vehicle assets onto the original RGB camera frames.

## Affine rule

For RGB-composite insertion, keep the background as the original camera RGB.

If affine/color correction is used for this path, apply it only to the inserted vehicle layer before alpha compositing. Do not apply affine to the full image and do not modify the original RGB background.

In practical terms:

- Background input: original `gs_para/images/*.jpg` or nuScenes `samples/CAM_*/*.jpg`.
- Vehicle input: rendered asset layer plus alpha.
- Composite output: `vehicle_affine_rgb * alpha + original_rgb * (1 - alpha)`.
- Forbidden for this path: affine-transforming the whole composite or the background.

This is different from the full GS-render workflow, where `frames/insert_render_affine` is a complete rendered scene image after affine correction.

## Permanent asset scale

Some vehicle assets have asset-level scale multipliers. These are permanent and scene-independent. They should be read from `vehicle_assets/asset_manifest.json`, not stored as one-off placement settings.

Current fixed multipliers:

```text
8_JGM9075LN_10: 1.3
13_665F:        2.0
```

When a renderer computes a base scale from the target box and asset extent, the final render scale should be:

```text
final_asset_scale = base_asset_scale * permanent_asset_scale_multiplier
```

If an asset does not define `permanent_asset_scale_multiplier`, treat it as `1.0`.

The Gaussian splat scale must follow the same final asset scale by default, for both enlargement and shrinkage:

```text
asset_gaussian_scale = final_asset_scale
```

Some assets also need an extra Gaussian radius multiplier when the geometry scale changes and the render starts to look point-like. This does not change the placement box or projected annotation size; it only inflates or deflates each Gaussian splat relative to the default synchronized scale:

```text
asset_gaussian_scale = final_asset_scale * permanent_asset_gaussian_scale_multiplier
```

Current extra Gaussian multipliers:

```text
13_665F: 4.0
```

If an asset does not define `permanent_asset_gaussian_scale_multiplier`, treat it as `1.0`.

`render_gs_para_insert_multi_vehicle_sequence.py` reads these fields from the manifest. When reusing an older `placement_selection.json`, it overwrites the permanent multipliers from `vehicle_assets/asset_manifest.json` before rendering, so old placement files do not lock in stale asset scale settings.

## Placement constraints

For random insertion, keep the coarse placement constraints:

- Avoid collision with ego trajectory.
- Avoid obvious overlap with existing scene vehicles.
- Infer valid road/free-space regions from existing vehicle poses and boxes so assets do not land inside buildings.
- Slight contact is acceptable; these checks are intentionally approximate for data diversity.
