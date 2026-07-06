# random_insert_v003_rgb_composite_multicam

六相机 camera-only nuScenes-style 随机插入数据集。

- 输入渲染目录：`/home/yifan/0_test/vehicle_asset_replay/dataset/nuscenes_f050/outputs/random_insert_dataset_v003_rgb_composite_scaled_allcams`
- 图像来源：每个相机的 `frames/original_with_inserted_asset_vehicle_affine`，也就是原始 RGB 背景上贴入车辆层；仅车辆层做 affine，背景不做 affine；永久资产缩放已生效
- 相机：CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK_LEFT, CAM_BACK_RIGHT, CAM_BACK
- Keyframe：40 帧
- `sample_data.json`：仅保留六路相机 keyframe，共 240 条
- Synthetic annotation：80 条，按任一相机 2D bbox 面积 >= 500 判断可见
- Original annotation：1449 条
- Synthetic annotation source：`multi_camera_insert_rgb_composite_vehicle_affine_scaled`

主要检查入口：

- `samples/CAM_*/*.jpg`：最终数据集图像
- `preview/multicam_samples_rgb_composite_vehicle_affine_grid.mp4`：六相机最终图像总览
- `preview/*_samples_rgb_composite_vehicle_affine.mp4`：每个相机的最终图像视频
- `render_summaries/CAM_*.json`：每个相机渲染和 bbox 记录
