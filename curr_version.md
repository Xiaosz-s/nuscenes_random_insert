当前这条链路，核心不是“先定一个 2D 贴图框，再把车图 paste 上去”，而是“先在 3D 世界里定插入车的静态位姿和 3D box，再按相机投影把资产渲出来，并把车的 Gaussian 真正并进 3DGS 场景里做一次统一渲染，最后保存整场景渲染图”。主入口是 [run_random_insert_v004_all_assets_random_grounded.sh](/home/yifan/0_test/nuscenes_random_insert/scripts/run_random_insert_v004_all_assets_random_grounded.sh:66)：先在 `CAM_FRONT` 选位置并渲染，再把同一份 `placement_selection.json` 复用到其余 5 个相机，最后打包数据集。当前默认主线保存的是 `frames/insert_render`，不再默认走 RGB composite 路线，而且默认关闭视频、scene affine 和大部分调试帧导出，只保留 dataset 真正需要的产物。

**放置逻辑**
- 候选点是在 [render_gs_para_insert_multi_vehicle_sequence.py](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:642) 里生成的：沿相机前向在 `18m~150m` 间按 `4m` 采样，横向用一组固定 lateral offsets，朝向直接跟首帧道路前向对齐。
- 它先用 `gs_para` 里的 `lidar_pose`、已有车辆 3D box、相机内外参做粗过滤：离 ego 轨迹太近不要，离已有车中心太近不要，道路横向边界太出格也不要，见 [246](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:246)、[277](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:277)、[473](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:473)。
- 可见性评估是在 [556](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:556) 做的：把候选 3D box 投影成每帧 2D bbox，要求 bbox 面积在阈值内、和 `dynamic_masks/vehicle` 重叠很小、且被已有车挡住的比例不能太高。
- 真正给某个 asset 落位时，会先按 manifest 里的永久缩放和 ground offset 改写这个候选的有效 3D box，再重新算一次可见性；然后还要满足“和已选插入车的 3D 间距足够大”和“跨帧 2D bbox IoU 不要太大”，见 [791](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:791)。

**放置后怎么贴图生成新图**
- 渲染在 [render_sequence](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:1196) 里做。它先按资产自身 3D extent 算 `asset_scale`，本质是“目标 3D 车长 / 资产原始 3D 尺寸”，再乘永久倍率；不是直接按 2D bbox 去拉伸图片，见 [263](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:263)、[1081](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:1081)。
- 每一帧里，每辆插入车都会重新投影 3D box；如果这一帧不在视野里，或者被已有车辆遮挡太多，就记到 `hidden_insertions`，不参与合成，见 [1288](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:1288)。
- 对可见车辆，renderer 会在黑底和白底各渲一次，再反推出 `asset_rgb + alpha`，见 [1124](/home/yifan/0_test/nuscenes_random_insert/src/render_gs_para_insert_multi_vehicle_sequence.py:1124)。当前默认不再用前景已有车的 bbox 去局部抹 alpha；这条旧遮挡逻辑只保留为可选模式。
- 当前默认的 `frames/insert_render` 不再是“scene render + 资产 alpha 合成”，而是把 scene Gaussian 和所有插入车 Gaussian 放进同一个 render 输入里直接统一渲染。旧的 layer-composite 路线仍保留为可选模式。
- 当前最终数据集默认使用 `frames/insert_render` 作为图像来源；如果仍需旧的 RGB composite 路线，可以改回 `frames/original_with_inserted_asset_vehicle_affine` 或 `frames/original_with_inserted_asset`。

最关键的一句是：当前实现里，“位置、大小、可见性”本质都由 3D 放置结果决定，2D bbox 主要是投影后的检查、遮挡估计和最终标注，不是先验地直接拿来决定贴图框。要是你愿意，我下一步可以继续把这套逻辑和你 `tips.md` 里想要的“基于道路上真实车 bbox 来决定放置和贴图”逐项对比一下，指出现在差在哪。
