# 第 09 项 · PM_000 单人视频推理

在 RehabAI 根目录运行。使用 macOS Apple Silicon、Python 3.12、FFmpeg 和两个 samples 原视频。已有 .venv 和模型时只需最后一行。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r member1/cv/requirements-macos-py312.txt
mkdir -p ../data/models
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -o ../data/models/pose_landmarker_full.task
.venv/bin/python member1/cv/pose_estimation.py
```

模型为 Pose Landmarker Full float16 v1，运行前核对 SHA-256。使用 VIDEO 模式，每个机位独立跟踪一个人。输入仅限 ../data/raw/REHAB24-6/samples 中 PM_000 两个原始 MP4。重跑会覆盖同名输出。

## 输出

目录为 ../data/processed/REHAB24-6/mediapipe/。每个机位导出 CSV 和 MP4，另有关键帧及 summary.csv。

- frame 从 1 开始，timestamp 为从零开始的视频秒数。检测到姿态时每帧 33 行，landmark_id 使用 MediaPipe 自己的编号。未检出时仅保留帧号和时间戳。
- x_px、y_px 是原图像素，z_norm 为相对深度。world_x/y/z 是模型估计的髋中心相对三维坐标，单位米，不能直接与动捕全局坐标逐点相减。
- visibility 与 presence 为模型输出。预览取肩、肘、腕、髋、膝、踝左右共 12 点，只画 visibility ≥ 0.5 的点及端点均通过的线。蓝色为人体左侧，橙色为右侧。阈值只用于显示。
- 检出人数上限为 1，画面存在旁人时可能跟错。检出率和可见度均不能证明位置准确。第 10 项再统一角度，第 13 项评估误差。

## PM_000 验收记录

两路成片各解码 1304 帧，CSV 帧号齐全。所有检出帧均有 33 个编号及有限数值。17 号第 9 帧未检出，保留空行，1290 帧全部 12 点达到显示阈值。18 号全部检出人体，右肘、右膝均有 0 帧达到显示阈值，右腕仅 1 帧。对本次右臂外展，优先使用正面机位。不能将侧面低可见度判为动作错误。
