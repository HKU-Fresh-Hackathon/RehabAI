# 成员 1 · 计算机视觉

- [cv](cv/) 包含姿态识别、运动特征、滤波和验证代码。[任务进度](cv/TASKS.md)
- [shared](shared/) 提供接口文档、数据读取示例和骨架回放工具。
- [tests](tests/) 包含自动化测试。

在 RehabAI 仓库根目录执行以下命令。先按[环境说明](cv/mediapipe.md)安装依赖。原始视频、模型和处理结果保存在与 RehabAI 平级的 data 目录。

```sh
.venv/bin/python -m unittest discover -s member1/tests
```

队友可从仓库根目录导入以下接口。

```python
from member1.shared.pose_client import frames, repetition, skeleton
from member1.cv.pose_api import PoseStream, video_frames
```

[离线交付包使用说明](shared/DELIVERY.md)中的独立调用方式保持不变。
