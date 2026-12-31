# PM_000 双机位对齐检查

在仓库根目录运行 `python3 member1/cv/visualize_skeleton.py`。需要 NumPy、Pillow、FFmpeg、ffprobe 及 Arial 或 DejaVu Sans。输入为仓库上一级 data/raw/REHAB24-6 内的 samples、2d_joints.zip、Segmentation.csv，以及 data/processed/REHAB24-6/reference_angles.csv。输出位于后者同级的 visualization 目录。

- 本次只检查 Ex1 的 PM_000。两个视频与各自的 30 FPS 二维投影均为 1304 帧。采用帧号 n 对应数组 n−1，时间 (n−1)/30 秒。18 号竖屏已匹配，不额外旋转。三个成片均解码得到 1304 帧。
- 五次动作每次取首帧、上行中段、右肩夹角最大帧、下行中段及末帧。双机位共 50 张截图，右侧橙色、左侧蓝色。运动方向一致，局部投影与人体轮廓存在偏差，侧面有遮挡。17 号有 177 帧的右手末端点 15 超出上缘，绘制的 12 点均在界内。
- alignment_report.csv 比较指定手臂区域相邻帧亮度变化总量和投影右腕速度的相关性。搜索 −10 至 +10 帧，正值代表取更晚的骨架。17 号峰值在 0 帧（0.9398）。18 号在 −1 帧（0.8539）与 0 帧（0.8522）非常接近，保留 0 帧。该方法只筛查明显偏移，不能证明逐帧精确同步。
- GT 为官方动作标签，3D REF 为动捕夹角。后续模型验证应使用未叠加文字和骨架的原视频，避免把标签输入模型。
