# nuScenes f050 多车随机插入六相机 affine 渲染流程

这份文档记录 `vehicle_asset_replay/dataset/nuscenes_f050` 当前可复现的数据生成流程，避免下次把“原视 RGB 拼接图”和“GS 渲染 affine 图”混用。

## 当前目标

给 `nuscenes_f050` 这一段场景随机放置一批新的车辆资产，生成一个 camera-only 的 nuScenes-style 数据集。

要求：

- 使用六个相机：`CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK_LEFT`, `CAM_BACK_RIGHT`, `CAM_BACK`
- 每个相机 40 个 keyframe
- 新车位置在六相机之间一致
- 图像来自 3DGS 渲染结果，并经过 affine 颜色校正
- 不使用原视 RGB 直接贴车的 composite 图作为最终数据集图像
- 元数据保留 nuScenes 的 `v1.0-trainval/*.json` 结构，只筛选为 camera-only

当前最终产物：

```text
vehicle_asset_replay/dataset/nuscenes_f050/generated_datasets/random_insert_v002_render_affine_multicam
```

## 关键目录

```text
vehicle_asset_replay/dataset/nuscenes_f050/
├── samples/                         # 原始 nuScenes 样本，六相机 + LIDAR_TOP placeholder
├── v1.0-trainval/                   # 原始过滤后的 nuScenes metadata
├── gs_para/                         # 3DGS 渲染使用的相机内外参、原图、动态 mask
├── nusences_generalization/
│   ├── scene_full_f050.ply           # 静态场景 3DGS
│   ├── apply_bilateral_affine.py     # affine 颜色校正脚本
│   └── bilateral_affine.pth.1        # affine 权重
├── vehicle_assets/
│   ├── asset_manifest.json           # 可插入车辆资产清单
│   └── *_mesh2splat.ply              # Mesh2Splat 转出的车辆 3DGS
├── outputs/                          # 渲染中间产物
└── generated_datasets/               # 最终可用数据集
```

## 相机索引

`gs_para/images` 和 `gs_para/extrinsics` 使用数字相机索引，脚本里映射如下：

```text
CAM_FRONT       -> 0
CAM_FRONT_LEFT  -> 1
CAM_FRONT_RIGHT -> 2
CAM_BACK_LEFT   -> 3
CAM_BACK_RIGHT  -> 4
CAM_BACK        -> 5
```

原始 `samples/CAM_*` 每路有 40 个 keyframe。`gs_para/images` 中每路有更多帧；当前最终数据集只取前 40 帧，对齐 nuScenes 的 40 个 keyframe。

## 重要原则

### 1. 六个相机必须复用同一个 placement

随机放置时先在一个参考相机上选点，保存：

```text
outputs/random_insert_dataset_v001_render40/placement_selection.json
```

后续六个相机都通过 `--placement-json` 读取这份结果。这样六个视角看到的是同一批车在同一世界坐标下的位置。

如果每个相机单独随机放置，会导致六路图像里的新车不是同一个场景，这是错误的。

### 2. 最终数据集使用 `insert_render_affine`

插入脚本会输出多种图：

```text
frames/insert_render/                  # 3DGS 渲染图，未做 affine
frames/insert_render_affine/           # 3DGS 渲染图，已做 affine，最终数据集使用这个
frames/scene_only/                     # 只渲染静态场景，未插入车
frames/scene_only_affine/              # 只渲染静态场景，已做 affine
frames/original_with_inserted_asset/   # 原视 RGB 上叠加新车的旧检查图，不作为最终数据集
frames/comparison_affine/              # 可视化对比图，只用于检查
```

最终 `samples/CAM_*/*.jpg` 必须来自：

```text
frames/insert_render_affine/*.png
```

不要用 `original_with_inserted_asset`。它是原视 RGB 叠加资产的检查图，不是完整 GS 渲染结果。

### 3. affine 默认会执行

`render_gs_para_insert_multi_vehicle_sequence.py` 默认 `--apply-affine=True`。不要加 `--no-apply-affine`，否则不会生成最终需要的 `insert_render_affine`。

affine 脚本和权重来自：

```text
nusences_generalization/apply_bilateral_affine.py
nusences_generalization/bilateral_affine.pth.1
```

## 当前 v002 的复现命令

先进入工作区：

```bash
cd /home/yifan/0_test
PY=/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python
SCRIPT=vehicle_asset_replay/dataset/nuscenes_f050/render_gs_para_insert_multi_vehicle_sequence.py
```

### 第一步：生成或复用随机放置结果

当前这版使用的 placement 已经存在：

```text
vehicle_asset_replay/dataset/nuscenes_f050/outputs/random_insert_dataset_v001_render40/placement_selection.json
```

对应资产：

```text
8_JGM9075LN_10
13_665F
```

如果需要从头生成类似 placement，可以用：

```bash
$PY $SCRIPT \
  --asset-ids 8_JGM9075LN_10 13_665F \
  --num-insertions 2 \
  --seed 23 \
  --camera CAM_FRONT \
  --max-visible-frames 40 \
  --render-frame-mode all_frames \
  --resolution-scale 1.0 \
  --out-dir vehicle_asset_replay/dataset/nuscenes_f050/outputs/random_insert_dataset_v001_render40
```

注意：这里 `--render-frame-mode all_frames` 会列出该相机所有帧，但 `--max-visible-frames 40` 会截取前 40 帧，用于匹配 nuScenes keyframe 数量。

### 第二步：六个相机复用同一个 placement 渲染

当前 v002 的六相机中间渲染目录：

```text
vehicle_asset_replay/dataset/nuscenes_f050/outputs/random_insert_dataset_v002_render40_allcams
```

复现命令：

```bash
cd /home/yifan/0_test
PY=/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python
SCRIPT=vehicle_asset_replay/dataset/nuscenes_f050/render_gs_para_insert_multi_vehicle_sequence.py
PLACEMENT=vehicle_asset_replay/dataset/nuscenes_f050/outputs/random_insert_dataset_v001_render40/placement_selection.json
ROOT=vehicle_asset_replay/dataset/nuscenes_f050/outputs/random_insert_dataset_v002_render40_allcams

for cam in CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT CAM_BACK_LEFT CAM_BACK_RIGHT CAM_BACK; do
  echo "=== RENDER $cam ==="
  "$PY" "$SCRIPT" \
    --placement-json "$PLACEMENT" \
    --camera "$cam" \
    --max-visible-frames 40 \
    --render-frame-mode all_frames \
    --resolution-scale 1.0 \
    --out-dir "$ROOT/$cam"
done
```

每个相机应生成：

```text
$ROOT/CAM_*/frames/insert_render_affine/000000.png ... 000039.png
$ROOT/CAM_*/videos/insert_render_affine.mp4
$ROOT/CAM_*/videos/comparison_affine.mp4
$ROOT/CAM_*/summary.json
```

检查六相机 affine 渲染帧数量：

```bash
find vehicle_asset_replay/dataset/nuscenes_f050/outputs/random_insert_dataset_v002_render40_allcams \
  -path '*/frames/insert_render_affine/*.png' | wc -l
```

期望输出：

```text
240
```

### 第三步：打包成 camera-only nuScenes-style 数据集

使用新脚本：

```text
vehicle_asset_replay/dataset/nuscenes_f050/build_multicam_render_affine_dataset.py
```

默认输入：

```text
outputs/random_insert_dataset_v002_render40_allcams
```

默认输出：

```text
generated_datasets/random_insert_v002_render_affine_multicam
```

运行：

```bash
cd /home/yifan/0_test
/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python \
  vehicle_asset_replay/dataset/nuscenes_f050/build_multicam_render_affine_dataset.py
```

它会：

- 读取六个相机的 `frames/insert_render_affine`
- 按原 nuScenes `sample_data.json` 的文件名写入 `samples/CAM_*/*.jpg`
- 只保留六路相机 keyframe 的 `sample_data`
- 过滤 `sensor`, `calibrated_sensor`, `ego_pose`
- 保留原始 `sample_annotation`，同时追加 synthetic annotations
- 为 synthetic instance 串好 `prev/next`
- 生成每个相机的预览视频和六相机总览视频

如果只想保留新插入车辆的 annotation，可以加：

```bash
--drop-original-annotations
```

默认情况下会保留原始 annotation，并追加 synthetic annotation。

## 当前 v002 输出摘要

输出目录：

```text
vehicle_asset_replay/dataset/nuscenes_f050/generated_datasets/random_insert_v002_render_affine_multicam
```

关键文件：

```text
README.md
generation_summary.json
samples/CAM_*/*.jpg
v1.0-trainval/*.json
preview/multicam_samples_render_affine_grid.mp4
preview/*_insert_render_affine.mp4
render_summaries/CAM_*.json
```

当前统计：

```text
sample_count: 40
sample_data_count: 240
camera_count: 6
images: 240
original_annotation_count: 1449
synthetic_annotation_count: 73
```

synthetic annotation 按“任意相机中 2D bbox 面积 >= 500”判断可见：

```text
8_JGM9075LN_10: 40
13_665F:        33
```

六相机总览顺序：

```text
CAM_BACK_LEFT, CAM_FRONT_LEFT, CAM_FRONT,
CAM_FRONT_RIGHT, CAM_BACK_RIGHT, CAM_BACK
```

总览视频：

```text
generated_datasets/random_insert_v002_render_affine_multicam/preview/multicam_samples_render_affine_grid.mp4
```

## 验证命令

### 1. 检查数据集图片和 metadata 数量

```bash
cd /home/yifan/0_test
/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python - <<'PY'
import json
from pathlib import Path
from collections import Counter, defaultdict

out = Path("vehicle_asset_replay/dataset/nuscenes_f050/generated_datasets/random_insert_v002_render_affine_multicam")
meta = out / "v1.0-trainval"

def load(name):
    return json.load(open(meta / name))

sensors = {x["token"]: x for x in load("sensor.json")}
calibrated = {x["token"]: x for x in load("calibrated_sensor.json")}
sample_data = load("sample_data.json")
annotations = load("sample_annotation.json")

channel_counts = Counter()
missing = []
for rec in sample_data:
    channel = sensors[calibrated[rec["calibrated_sensor_token"]]["sensor_token"]]["channel"]
    channel_counts[channel] += 1
    if not (out / rec["filename"]).exists():
        missing.append(rec["filename"])

print("sample_data_count", len(sample_data))
print("channel_counts", dict(channel_counts))
print("missing_files", len(missing))
print("jpg_count", len(list((out / "samples").glob("CAM_*/*.jpg"))))
print("synthetic_annotations", sum(1 for ann in annotations if ann.get("synthetic")))
print("synthetic_assets", Counter(ann.get("asset_id") for ann in annotations if ann.get("synthetic")))
PY
```

期望：

```text
sample_data_count 240
missing_files 0
jpg_count 240
```

### 2. 检查输出图片确实来自 `insert_render_affine`

这个检查会比较输出 JPG 与 `insert_render_affine` 源 PNG、原始 RGB 的 PSNR。输出 JPG 因为有 JPEG 压缩，和 PNG 不会完全一致，但应该明显更接近 `insert_render_affine`。

```bash
cd /home/yifan/0_test
/home/yifan/miniforge3/envs/gaussian_splatting_5090/bin/python - <<'PY'
import json, math
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np

root = Path("vehicle_asset_replay/dataset/nuscenes_f050")
out = root / "generated_datasets/random_insert_v002_render_affine_multicam"
render = root / "outputs/random_insert_dataset_v002_render40_allcams"
meta = out / "v1.0-trainval"
cams = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_BACK"]

def load(path):
    return json.load(open(path))

sensors = {x["token"]: x for x in load(meta / "sensor.json")}
calibrated = {x["token"]: x for x in load(meta / "calibrated_sensor.json")}
sample_data = load(meta / "sample_data.json")
by_cam = defaultdict(list)
for rec in sample_data:
    cam = sensors[calibrated[rec["calibrated_sensor_token"]]["sensor_token"]]["channel"]
    by_cam[cam].append(rec)
for cam in by_cam:
    by_cam[cam].sort(key=lambda x: x["timestamp"])

def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else 10 * math.log10((255 * 255) / mse)

for cam in cams:
    rec = by_cam[cam][0]
    out_img = cv2.imread(str(out / rec["filename"]))
    render_img = cv2.imread(str(render / cam / "frames/insert_render_affine/000000.png"))
    original_img = cv2.imread(str(root / rec["filename"]))
    print(cam, "out_vs_render", round(psnr(out_img, render_img), 2), "out_vs_original", round(psnr(out_img, original_img), 2))
PY
```

当前抽样结果大致是：

```text
out_vs_render:   45-50 dB
out_vs_original: 16-26 dB
```

这说明最终 samples 确实来自 `insert_render_affine`，不是原视 RGB。

### 3. 检查六相机总览视频帧数

```bash
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=nb_read_frames \
  -of default=nokey=1:noprint_wrappers=1 \
  vehicle_asset_replay/dataset/nuscenes_f050/generated_datasets/random_insert_v002_render_affine_multicam/preview/multicam_samples_render_affine_grid.mp4
```

期望：

```text
40
```

## 常见坑

### 坑 1：只做了 CAM_FRONT

旧脚本：

```text
build_camera_only_insert_dataset.py
```

只适合单相机 CAM_FRONT 的旧测试，不适合当前六相机最终数据集。

当前六相机流程必须使用：

```text
build_multicam_render_affine_dataset.py
```

### 坑 2：用了原视 RGB composite

如果最终图像来自：

```text
frames/original_with_inserted_asset
```

那就错了。它不是完整的 GS 渲染图。

当前最终图像必须来自：

```text
frames/insert_render_affine
```

### 坑 3：六相机没有复用 placement

必须用：

```text
--placement-json outputs/random_insert_dataset_v001_render40/placement_selection.json
```

否则不同相机会各自随机放置，新车位置会互相不一致。

### 坑 4：忘了 affine

渲染脚本默认会做 affine。不要加：

```text
--no-apply-affine
```

如果输出目录没有 `frames/insert_render_affine`，说明 affine 没有成功执行。

### 坑 5：渲染帧数和 nuScenes keyframe 数不一致

最终数据集按原始 nuScenes `sample_data.json` 打包，当前每个相机 40 个 keyframe。渲染目录也应该每路有 40 张 `insert_render_affine/*.png`。

如果渲染了 79 帧，需要额外决定如何映射到 sample_data；当前脚本默认按前 40 帧对应原始 40 个 keyframe。

## 当前新增脚本职责

`build_multicam_render_affine_dataset.py` 的职责非常窄：

- 输入：六相机渲染中间目录
- 图像源：`frames/insert_render_affine`
- 输出：camera-only nuScenes-style 数据集
- 不重新渲染
- 不重新随机选点
- 不修改车辆资产

重新选点和渲染由：

```text
render_gs_para_insert_multi_vehicle_sequence.py
```

负责。

## 以后扩展建议

后续如果要批量多个场景，可以保持同样分层：

1. 每个场景先生成 `placement_selection.json`
2. 六相机复用 placement 渲染出 `insert_render_affine`
3. 用 `build_multicam_render_affine_dataset.py` 打包
4. 用验证命令确认 `sample_data_count = 6 * keyframe_count`
5. 用 PSNR 检查确保最终 samples 来自 render affine，而不是原始 RGB
