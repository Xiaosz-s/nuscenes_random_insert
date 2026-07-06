# V003 生成链

这份说明对应当前复制版工程里的目标数据集：

- `/home/yifan/0_test/nuscenes_f050_random_insert_v003_rgb_composite_multicam_build/output/random_insert_v003_rgb_composite_multicam`

对应数据副本根目录：

- `/home/yifan/0_test/00_dataset/vehicle_asset_replay/nuscenes_f050_random_insert_v003_rgb_composite_multicam_build_data`

车辆资产根目录：

- `/home/yifan/0_test/00_dataset/self/Gauss_Vehicle_Assets/vehicle_assets`

## 第 0 步：数据根目录

这条链会直接使用下面这些场景数据副本：

- `gs_para/`
- `v1.0-trainval/*.json`
- `nusences_generalization/apply_bilateral_affine.py`
- `nusences_generalization/bilateral_affine.pth.1`

车辆资产从独立资产目录读取：

- `vehicle_assets/asset_manifest.json`
- `vehicle_assets/*_mesh2splat.ply`
- `vehicle_assets/source_glbs/*.glb`

## 第 1 步：复用 placement，生成六相机 RGB composite 中间结果

placement 来源：

- `../output/random_insert_dataset_v001_render40/placement_selection.json`

中间渲染根目录：

- `../output/random_insert_dataset_v003_rgb_composite_scaled_allcams/`

主脚本：

- `../src/render_gs_para_insert_multi_vehicle_sequence.py`

这一支的关键点：

- 六个相机分别输出
- 复用旧的 placement，不重新随机选点
- 先渲染车辆层和 alpha
- 再贴回原始 RGB 背景
- 保留的是 RGB composite 路线，不是完整场景 `insert_render_affine` 路线

每个相机会看到这些关键帧目录：

- `frames/asset_only`
- `frames/asset_alpha`
- `frames/original_with_inserted_asset`
- `frames/original_with_inserted_asset_bbox`
- `frames/comparison`

## 第 2 步：只对车辆层做 affine

脚本：

- `../src/apply_vehicle_layer_affine_to_multicam_outputs.py`

输入：

- 各相机的 `frames/asset_only`
- 各相机的 `frames/asset_alpha`
- 数据根目录下 `gs_para/images/*.jpg`

输出：

- `frames/asset_only_vehicle_affine`
- `frames/original_with_inserted_asset_vehicle_affine`
- `frames/original_with_inserted_asset_vehicle_affine_bbox`

规则：

- affine 只作用在插入车辆层
- 原始 RGB 背景不做 affine

## 第 3 步：打包成最终 nuScenes-style 数据集

脚本：

- `../src/build_multicam_render_affine_dataset.py`

默认输入 render root：

- `../output/random_insert_dataset_v003_rgb_composite_scaled_allcams`

默认输出：

- `../output/random_insert_v003_rgb_composite_multicam`

这一版默认图像来源已经改成：

- `frames/original_with_inserted_asset_vehicle_affine`

也就是说最终图像来自：

- 原始 RGB 背景
- 加上插入车辆层
- 并且只对车辆层做过 affine

不是来自：

- `frames/insert_render_affine`
