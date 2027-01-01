# 第 15 项 · 本地预览

在 Finder 双击 member1/camera.command，或从 RehabAI 运行以下命令。需要第 09 项环境与模型。首次在系统弹窗允许启动程序访问摄像头，若超时请重新启动。默认不保存画面、不联网。Q、Esc 或关闭窗口退出。

```sh
member1/camera.command
member1/camera.command --camera 1
member1/camera.command --video ../data/raw/REHAB24-6/samples/PM_000-Camera17-30fps.mp4 --seconds 10
member1/camera.command --headless --jsonl
```

最后一条供负责人 4 通过子进程读取 stdout，每行一个 v1.0 姿态 JSON，日志走 stderr。无界面运行用 Ctrl+C 终止。摄像头时间戳采用本地单调时钟相对秒数；回放采用源视频时间。滤波窗口按帧计，默认以 30 FPS 为目标。12 点不完整时只显示仍可用的角度。FPS 为近期处理帧率，ms 仅统计推理调用。

回放实测 288 帧、28.7 FPS、推理中位数 11.9 ms、P95 14.2 ms。真机授权已通过。30 秒处理 848 帧，28.2 FPS，推理中位数 13.2 ms，P95 13.4 ms。全部帧通过 JSON、帧号及时间戳检查。完整帧 31（3.66%），从不完整到完整 2 次，未区分缺失原因。待稳定全身取景复测及负责人 4 联调。
