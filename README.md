# nuscenes_random_insert

这个目录是放在 `0_test` 根下的一份 nuScenes 随机插入整理工程，对应目标数据集：

- `output/random_insert_v003_rgb_composite_multicam`

它不是链接入口，而是把这条生成链会用到的脚本、文档、关键输出都直接复制到这里。

## 目录结构

- `src/`
  - 这条 v003 生成链会用到的脚本副本
  - 默认路径已经改到这份复制版布局
- `output/`
  - `random_insert_dataset_v001_render40`
  - `random_insert_dataset_v003_rgb_composite_scaled_allcams`
  - `random_insert_v003_rgb_composite_multicam`
- `md/`
  - 相关说明文档副本
  - 以及补充的 `V003_GENERATION_CHAIN.md`

## 数据位置

nuScenes / gs_para / affine 相关数据副本放在：

- `/home/yifan/0_test/00_dataset/vehicle_asset_replay/nuscenes_f050_random_insert_v003_rgb_composite_multicam_build_data`

里面包含这条链需要的场景数据：

- `gs_para/`
- `nusences_generalization/`
- `v1.0-trainval/`

车辆资产现在使用独立资产目录：

- `/home/yifan/0_test/00_dataset/self/Gauss_Vehicle_Assets/vehicle_assets`
- 默认 manifest：`/home/yifan/0_test/00_dataset/self/Gauss_Vehicle_Assets/vehicle_assets/asset_manifest.json`

## 这份副本覆盖的链路

1. 复用 `output/random_insert_dataset_v001_render40` 的 placement
2. 生成六相机 `output/random_insert_dataset_v003_rgb_composite_scaled_allcams`
3. 只对车辆层做 affine
4. 打包成最终 `output/random_insert_v003_rgb_composite_multicam`

详细链路见：

- `md/V003_GENERATION_CHAIN.md`


# nuscenes_random_insert

这个项目用于把外部车辆资产随机插入到 nuScenes 风格的多相机道路场景里，并导出成可直接使用的 camera-only 数据集。

核心思路是：

1. 基于 `gs_para` 场景相机、位姿和动态掩码，在道路可用区域里自动挑选若干插入位置。
2. 使用 Gaussian Splatting 车辆资产，把车辆渲染到 6 路相机图像中。
3. 将资产与 3DGS 场景一起渲染，输出整场景插入结果。
4. 把渲染结果整理成 nuScenes 风格的数据目录、`sample_data.json`、`sample_annotation.json` 和预览视频。

## 这个项目现在主要在做什么

当前主线任务是“随机插车数据生成”，也就是：

- 从资产清单里选一批可用车辆资产。
- 在场景中自动找位置，尽量避免不合理插入。
- 生成六相机同步的 3DGS 整场景渲染图。
- 构建一套新的多相机 synthetic 数据集。

当前的 grounded 版本已经加入了比较实用但不追求特别严格的放置约束：

- 尽量不和自车轨迹相撞。
- 尽量不和场景中已有车辆重叠。
- 用场景中已有车辆的横向分布，启发式约束插入车不要明显顶到建筑/路外。
- 允许轻微接触，不做特别硬的几何碰撞判定。

## 主流程

当前最常用的入口脚本是：

- `scripts/run_random_insert_v004_all_assets_random_grounded.sh`

它会顺序完成下面几步：

1. 在 `CAM_FRONT` 上选插入位置并渲染。
2. 复用同一份 `placement_selection.json` 到其余 5 个相机。
3. 可选地对车辆层单独应用 affine 适配。
4. 构建最终的 nuScenes 风格多相机数据集，默认保存 3DGS 整场景渲染图。
5. 输出最终 `v1.0-trainval/*.json`，并可选生成预览视频、渲染摘要等调试产物。

当前默认是“最小结果”模式：

- 最终保留 `dataset/` 结果为主
- 默认不生成预览视频
- 默认不保留 render root
- 默认不导出 comparison / bbox / affine 这类调试视频
- 默认把插入车的 Gaussian 真正并进 scene Gaussian，一次统一渲染 `frames/insert_render`
- 默认不再用前景已有车的 2D bbox 去局部抹掉插入车 alpha
- 这些额外产物都可以用开关重新打开

## 关键脚本

- `src/render_gs_para_insert_multi_vehicle_sequence.py`
  负责多车插入的候选点生成、约束筛选、6 相机渲染摘要输出。

- `src/build_sam_vehicle_mask_tracks.py`
  使用 `/home/yifan/0_test/SAM2` 的 Grounding DINO + SAM2，对原始 RGB 中车辆生成 instance mask，并用 3D box 投影匹配回 nuScenes/gs_para 的 `instance_token`，输出可跨帧、跨相机复用的原车 mask 轨迹缓存。

- `src/apply_vehicle_layer_affine_to_multicam_outputs.py`
  可选脚本，只在仍需导出 RGB composite 变体时对车辆层做 affine 风格对齐。

- `src/build_multicam_render_affine_dataset.py`
  负责把多相机渲染结果整理成最终数据集。

- `scripts/run_random_insert_v004_all_assets_random_grounded.sh`
  负责把上面几个步骤串起来，作为当前主入口。

- `scripts/run_random_insert_v005_rgb_sam_occlusion.sh`
  新的原图背景路线：先构建/复用 SAM 原车 mask 轨迹，再只渲染插入车辆层，最终输出 `frames/original_with_inserted_asset_sam_occluded`，用已关联到 `instance_token` 的原车 mask 和深度关系遮挡新资产，不使用 3DGS scene 背景。

## 主要输入

- `gs_para` 场景数据
  包含图像、相机内外参、激光雷达位姿、动态掩码等。

- 车辆资产清单
  例如：
  `output/asset_manifest_13_665F_gs0p5x.json`

  清单里会记录：

- 资产 `ply/glb` 路径
- 资产缩放倍率
- Gaussian 缩放倍率
- 针对个别资产的地面偏移修正

## 当前默认输出

渲染中间结果一般在：

- `output/.../random_insert_dataset_v004_all_assets_random_grounded*/`

最终多相机数据集一般在：

- `output/.../random_insert_v004_all_assets_random_grounded_gs_render_multicam*/`

最终目录里通常会包含：

- `samples/CAM_*/*.jpg`
- `v1.0-trainval/*.json`
- `generation_summary.json`

只有在显式打开对应选项时，才会额外包含：

- `preview/*.mp4`
- `render_summaries/CAM_*.json`
- 中间 `render/` 目录及其逐帧 PNG / 视频

## 当前脚本常用参数

`scripts/run_random_insert_v004_all_assets_random_grounded.sh` 支持用环境变量改配置，常用项包括：

- `PY`
- `MANIFEST`
- `RENDER`
- `OUT`
- `SEED`
- `FPS`
- `NUM_INSERTIONS`
- `PLACEMENT_POLICY`
- `TOP_K`
- `MIN_INSERT_CLEARANCE`
- `MAX_INSERT_BBOX_IOU`
- `FRONT_OCCLUSION_MODE`
- `FINAL_IMAGE_SUBDIR`
- `APPLY_VEHICLE_LAYER_AFFINE`
- `APPLY_SCENE_AFFINE`
- `RENDER_FRAME_EXPORT_PROFILE`
- `INSERT_RENDER_MODE`
- `RENDER_WRITE_VIDEOS`
- `KEEP_RENDER`
- `PRUNE_DATASET_EXTRAS`

示例：

```bash
RENDER=output/20260703/random_insert_dataset_v004_all_assets_random_grounded_fix \
OUT=output/20260703/random_insert_v004_all_assets_random_grounded_gs_render_multicam_fix \
scripts/run_random_insert_v004_all_assets_random_grounded.sh
```

其中 `FRONT_OCCLUSION_MODE` 目前支持：

- `ignore`
  默认值。不使用已有车辆前景遮挡来过滤插入车，也不做 bbox-based alpha 抹除。
- `filter`
  只把已有车辆前景遮挡当作可见性过滤条件。
- `filter_and_mask`
  旧行为。除了过滤，还会用前景车辆 bbox 去局部抹掉插入车 alpha。

其中 `INSERT_RENDER_MODE` 目前支持：

- `joint_scene_render`
  默认值。把插入车的 Gaussian 和 scene Gaussian 放到同一个 render 输入里，直接输出统一渲染的 `frames/insert_render`。
- `layer_composite`
  旧行为。先单独渲场景，再把插入车层按 alpha 合成到场景图上。

## v005：原始 RGB 背景 + SAM 原车遮挡

入口：

```bash
scripts/run_random_insert_v005_rgb_sam_occlusion.sh
```

默认行为：

- SAM 项目：`/home/yifan/0_test/SAM2`
- SAM mask 轨迹缓存：`output/sam_vehicle_mask_tracks_f050`
- 每次运行默认新建时间戳目录：`output/YYYYmmdd_HHMMSS/`
- 中间 composite：`output/YYYYmmdd_HHMMSS/render/CAM_*/frames/original_with_inserted_asset_sam_occluded`
- 最终数据集：`output/YYYYmmdd_HHMMSS/dataset`
- 如需固定目录，可显式传 `RUN_TIMESTAMP`、`RUN_ROOT`、`RENDER` 或 `OUT`

这条路线保留 nuScenes 原始多相机 RGB 作为背景；`build_sam_vehicle_mask_tracks.py` 会把 SAM 分出的车辆 mask 通过 3D box 投影匹配回 `instance_token`，渲染插入资产时只在更近的原车 mask 区域抹掉插入车 alpha。不同 seed 的随机插车可以复用同一份 `SAM_MASK_ROOT`。

## 插入车辆资产调色

渲染脚本支持对插入车辆资产做颜色调整。入口脚本默认不再做全局变暗，基础参数都是 identity：亮度 `1.0`、曝光 `0.0`、对比度 `1.0`、饱和度 `1.0`、gamma `1.0`、RGB multiplier `1.0 1.0 1.0`。如需临时全局调整，可以显式传：

```bash
ASSET_COLOR_BRIGHTNESS=0.68 \
ASSET_COLOR_SATURATION=0.92 \
ASSET_COLOR_GAMMA=1.05 \
scripts/run_random_insert_v005_rgb_sam_occlusion.sh
```

也可以直接传给 Python 渲染器：

```bash
--asset-color-brightness 0.68 \
--asset-color-exposure 0.0 \
--asset-color-contrast 1.0 \
--asset-color-saturation 0.92 \
--asset-color-gamma 1.05 \
--asset-color-rgb-multiplier 1.0 1.0 1.0
```

用于快速可视化调参的本地网页：

```bash
python src/preview_asset_color_tuning.py \
  --render-dir output/20260703/random_insert_dataset_v003_rgb_composite_scaled_allcams/CAM_FRONT \
  --port 8765
```

打开 `http://127.0.0.1:8765/` 后可以拖动滑杆预览，点击 `Save JSON` 会把参数保存到对应 render 目录的 `asset_color_tuning.json`。v005 路线默认 `RENDER_FRAME_EXPORT_PROFILE=composite_with_asset_layers`，会保留 `frames/asset_only` 和 `frames/asset_alpha` 给这个预览器使用；如果改回 `composite_only`，预览器就没有可调的车辆层。

如果需要直接按“具体车辆资产 + 相近颜色区域”细调，不依赖场景，用资产直调版本：

```bash
python src/preview_asset_direct_palette_tuning.py \
  --asset-manifest output/asset_manifest_13_665F_gs0p5x.json \
  --config output/asset_palette_tuning/asset_palette_tuning.json \
  --port 8766
```

这个页面直接读取每个资产的 `*_mesh2splat_views/*.png`。选中某辆车后，在车身颜色上点击生成/更新一条软匹配规则，再调 `Radius`、`Softness`、`Strength` 和亮度/饱和度/RGB 等参数。规则不会把选中的区域变成统一颜色，而是对相近颜色整体做同一组变换，保留原来的明暗和颜色分布。点击 `Save` 后会保存到：

```text
output/asset_palette_tuning/asset_palette_tuning.json
```

后续复用：

```bash
ASSET_COLOR_TUNING_CONFIG=output/asset_palette_tuning/asset_palette_tuning.json \
scripts/run_random_insert_v005_rgb_sam_occlusion.sh
```

## 批量生成 10 个 sample

新增入口：

- `scripts/run_random_insert_batch_10.sh`

这个 batch runner 会复用当前 grounded 主流程，对每个 sample：

1. 从同一个 `gs_para` 场景和同一个 `MANIFEST` 出发。
2. 使用 `seed_i = BASE_SEED + i` 生成不同随机插车结果。
3. 不同 seed 会让 `shuffle-assets` 和 `random_top_k` 放置结果都变化，所以车辆组合和插入位置都会变化。
4. 如果不传 `NUM_INSERTIONS`，则每个 sample 的插入辆数会在 `MIN_INSERTIONS` 到 `MAX_INSERTIONS` 之间随机。
5. 分别输出独立的 `render/` 和 `dataset/`。
6. 在 `BATCH_ROOT/batch_summary.json` 汇总所有 sample 的 seed、路径和插入摘要。

常用环境变量：

- `BATCH_SIZE`
- `BASE_SEED`
- `BATCH_ROOT`
- `MANIFEST`
- `NUM_INSERTIONS`
- `MIN_INSERTIONS`
- `MAX_INSERTIONS`
- `FPS`
- `PLACEMENT_POLICY`
- `TOP_K`
- `MIN_INSERT_CLEARANCE`
- `MAX_INSERT_BBOX_IOU`

默认目录结构类似：

```text
output/samples
├── sample_000/
│   ├── render/
│   └── dataset/
├── sample_001/
│   ├── render/
│   └── dataset/
...
└── batch_summary.json
```

其中每个 `dataset/` 内仍保持当前 nuScenes 风格结构：

- `samples/CAM_*/*.jpg`
- `v1.0-trainval/*.json`
- `generation_summary.json`

默认 `PRUNE_DATASET_EXTRAS=1`，也就是 batch 完成并写好 `batch_summary.json` 之后，会自动删掉每个 `dataset/` 里的：

- `preview/`
- `README.md`
- `render_summaries/`

另外，batch 入口现在默认还会：

- 用 `BUILD_SKIP_PREVIEW_ASSETS=1` 跳过生成 `dataset/preview/`
- 用 `BUILD_SKIP_RENDER_SUMMARIES=1` 跳过生成 `dataset/render_summaries/`
- 用 `BUILD_SKIP_README=1` 跳过生成 `dataset/README.md`
- 用 `KEEP_RENDER=0` 在 sample 完成后自动删掉 `sample_XXX/render/`

也就是说，默认最终只保留：

- `generation_summary.json`
- `samples/`
- `v1.0-trainval/`

最小运行命令：

```bash
BATCH_SIZE=10 \
BASE_SEED=42 \
NUM_INSERTIONS=8 \
MANIFEST=output/asset_manifest_13_665F_gs0p5x.json \
BATCH_ROOT=output/20260703/batch_random_insert_10 \
scripts/run_random_insert_batch_10.sh
```

如果你希望每个 sample 的车辆数量也随机，可以不传 `NUM_INSERTIONS`，改用：

```bash
BATCH_SIZE=10 \
BASE_SEED=42 \
MIN_INSERTIONS=2 \
MAX_INSERTIONS=8 \
MANIFEST=output/asset_manifest_13_665F_gs0p5x.json \
BATCH_ROOT=output/20260703/batch_random_insert_10_random_count \
scripts/run_random_insert_batch_10.sh
```

如果你想像这次排查遮挡/抖动问题一样保留中间结果，可以显式打开：

```bash
KEEP_RENDER=1 \
BUILD_SKIP_PREVIEW_ASSETS=0 \
BUILD_SKIP_RENDER_SUMMARIES=0 \
BUILD_SKIP_README=0 \
PRUNE_DATASET_EXTRAS=0 \
BATCH_SIZE=3 \
BASE_SEED=52 \
MIN_INSERTIONS=2 \
MAX_INSERTIONS=8 \
MANIFEST=output/asset_manifest_13_665F_gs0p5x.json \
BATCH_ROOT=output/20260703/batch_random_insert_3_inspect_seed52 \
scripts/run_random_insert_batch_10.sh
```

## 合并 batch 样本

如果你要把同一个 batch 里的多个 `sample_XXX/dataset` 合并成一个新的训练集，不能只拼接图片和 JSON，因为这些 sample 默认会复用同一套：

- `samples/CAM_*/*.jpg` 文件名
- `scene/sample/sample_data/ego_pose/instance/sample_annotation` token

当前已经提供合并入口：

- `scripts/merge_random_insert_batch_10.sh`

它会做两件事：

1. 把每张图重命名成 `sample_XXX__原文件名.jpg`
2. 把相关 token 全部重写，避免和同 batch 其他 sample 冲突

示例：

```bash
BATCH_ROOT=output/20260703/batch_random_insert_10 \
OUT=output/20260703/batch_random_insert_10_merged \
scripts/merge_random_insert_batch_10.sh
```

默认图片命名规则：

```text
samples/CAM_FRONT/sample_000__n008-...jpg
samples/CAM_BACK/sample_007__n008-...jpg
```

合并后的目录会包含：

- `samples/CAM_*/*.jpg`
- `v1.0-trainval/*.json`
- `merge_summary.json`
