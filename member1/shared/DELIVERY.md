# PM_000 离线姿态包 · v1.0

解压后在本目录运行。c17 为正面，c18 为侧面。源自 [REHAB24-6](https://zenodo.org/records/13305826)，仅含预测数据和分段编号。按原数据集许可使用。无需安装 MediaPipe 即可读取。

## 负责人 2 · 读取第 1 次动作

```python
from pose_client import repetition
rows = repetition('PM_000_c17.jsonl', 1)
print(len(rows), rows[0]['frame_id'], rows[-1]['frame_id'])  # 198 180 377
series = [(p['timestamp'], p['angles']['right_shoulder']) for p in rows]
```

也可直接读 CSV。每行一帧，角度为滤波后的度数，时间为从 0 开始的秒。帧号从 1 开始。两机位是同一人同一次动作，不能拆入不同训练和测试集。未分段时 repetition_number 为空。模型预测未使用参考角度或正误标签。

## 负责人 4 · 回放

双击 pose_viewer.html 选择其中一个 JSONL 文件。浏览器按 30 FPS 回放骨架，绘制逻辑见 drawPose。Python 可用以下调用获取点和连线。

```python
from pose_client import frames, skeleton
for p in frames('PM_000_c17.jsonl'):
    points, edges = skeleton(p, 960, 540)
    # 用 points[a] 和 points[b] 连接 edges 中每一对 (a,b)
```

x/y 为未镜像原图像素。Python 函数按满幅缩放，若等比例留边还需加偏移。左右以人体为准。

## 数据约定

JSONL 每行一个 JSON。angles 为八个平滑后三维夹角，trunk_tilt 为无符号躯干倾角，raw_metrics 保留九项滤波前值。landmarks 为 12 点，visibility 低于 0.5 的点为 null。confidence 为完整点集的最低可见度，否则为空。valid 表示 12 点和 8 角齐全，不代表动作正确。缺点仍可画其他关节。侧面右肘不可用，禁止把缺失当作零角度。每个指标的 status 可为 ok、gap（短缺失）、lost（丢失）、reset（初始或重新入画）、resume（短缺失恢复）。保持时间轴，不要将缺失行拼接成连续测量。
