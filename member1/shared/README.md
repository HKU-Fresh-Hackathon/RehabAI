# 逐帧姿态接口 v1.0（待负责人 2、4 确认）

每条 JSON 对应一个人的一帧。两个样例是同一时刻的不同情境，不能当连续帧。队友无需下载数据集就能读取样例。

- [完整帧](pose_example.json) 来自 REHAB24-6 的 PM_000、相机 17、第 180 帧。像素来自官方 2D 投影，角度来自 3D 骨架。完整只表示字段可用，不评价动作正误。
- [模拟遮挡](pose_occluded.json) 在该帧上移除右腕及右肘角度。它不代表实测遮挡检测效果。

## 字段约定

| 字段 | 读取方式 |
|---|---|
| version / source | 版本字符串 1.0 和数据来源。模拟样例禁止混入训练集 |
| stream_id / frame_id | 流标识及从 1 开始的帧号。换视频、机位或摄像头会话时换流标识 |
| timestamp | 从流开始的秒数。样例用 (frame_id - 1) / 30，待任务 08 核对。实时用单调时钟相对时间 |
| landmarks | 人体自身的 left / right 加下划线和 shoulder、elbow、wrist、hip、knee、ankle，共 12 个固定键。不可用的点保留键并写 null |
| x / y | 原始未镜像图像的像素坐标，左上为原点，向右、向下为正。画布随原图同步缩放和镜像。原图尺寸由视频流提供 |
| visibility | 单点可见度 0–1，来源未提供时为 null。不得把动捕第 4 列当可见度 |
| confidence | 所有 12 点均有可见度时取最小值，否则 null。与动作分类置信度无关 |
| angle_space | world_3d 表示空间夹角，image_2d 表示像素平面夹角。不同空间分开评估 |
| angles | 双侧各 4 个几何夹角，单位度，范围 0–180。无法计算时保留键并写 null，禁止 NaN |
| valid | 12 点与 8 个角均非空时为 true。任何缺失均为 false，未知可见度本身不触发缺失 |

角度取同侧三个点，中间点为顶点。肩用髋、肩、肘，肘用肩、肘、腕，髋用肩、髋、膝，膝用髋、膝、踝。伸直的膝接近 180°。这些值是几何夹角。

## 联调验收

- 负责人 2 请确认能读取 angles、timestamp 和 angle_space。默认跳过 valid=false 的帧，保留时间间隔，不将 null 补成零。动作分段和标签另走索引表。
- 负责人 4 请确认能用原图像素绘制肩线、髋线、同侧肩肘腕、肩髋膝踝。遮挡时跳过缺点和相关连线，显示数据不完整。镜像时保留人体自身左右命名。
- 待双方确认像素坐标、时间单位和缺失处理后关闭任务 06。实际视频与摄像头接入另行验收。

从仓库根目录运行 `python3 -m unittest discover -s member1/tests` 校验样例。重新生成使用 `python3 -m member1.cv.make_examples`，需要 NumPy 和仓库上一级 data/raw/REHAB24-6 中的两个关节压缩包。

## 第 12 项 · 实际数据

[读取与绘制说明](DELIVERY.md) 中的示例按解压后的目录编写。在仓库根目录则从 member1.shared.pose_client 导入，数据位于 ../data/processed/REHAB24-6/delivery/。仅旧样例不含 width、height 等扩展字段，回放器使用新导出的 JSONL。

- 重放第 09 项缓存，运行 `.venv/bin/python -m member1.cv.pose_api`。分段来自 mocap_index.csv。
- 直接推理在仓库根目录使用 `from member1.cv.pose_api import video_frames`，迭代 `video_frames(path)` 获得同一格式字典。需要第 09 项模型，单人 30 FPS。没有动作分段时 repetition_number 为空。
- 每帧有 33 个 MediaPipe 关键点时，可为每路创建独立的 `PoseStream(stream_id)`，逐帧调用 `update(points, width, height)`。列为 x_px、y_px、visibility、world_x、world_y、world_z，未检出传 None。每个视频必须重新初始化。
