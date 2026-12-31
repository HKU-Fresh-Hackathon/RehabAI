# 第 14 项 · UCO 数据范围与角度复算

## 结论

用公开三维点复算肘、膝三点夹角，检查代码跨数据格式的一致性。两边使用同一份动捕坐标，结果不能用来衡量 MediaPipe 的视频预测误差。没有对应的躯干参考点，未验证肩、髋角度和躯干倾斜。

| 关节 | 可比较帧 | 排除帧 | 可比较占比 |
|---|---:|---:|---:|
| 左膝 | 87831 | 382 | 99.57% |
| 右膝 | 76782 | 9913 | 88.57% |
| 左肘 | 63086 | 315 | 99.50% |
| 右肘 | 62037 | 57 | 99.91% |
| 合计 | 289736 | 10667 | 96.45% |

27 人、16 项动作的 432 条记录中有 37 条无帧，其余 395 条共 300403 帧。各记录可比较帧数与 n_valid_frames 全部一致。复用 export_angles.angles 计算同侧髋膝踝或肩肘腕夹角。最大绝对差 3.98×10⁻¹³ 度，超过 0.01 度的帧数为 0。右膝缺失较多，分组比较时需报告有效分母。

## 来源与复现

- 原版 [UCO Physical Rehabilitation](https://www.uco.es/investiga/grupos/ava/portfolio/ucophyrehab/) 提供配对视频、二维投影与三维坐标，项目页要求提交姓名、机构及研究目的申请。未发出申请。
- Aguilar-Ortega 等，[UCOPhyRehab++ 具体版本](https://doi.org/10.5281/zenodo.17935737)，Zenodo，2025，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目转换了字段并生成汇总。依据[论文数据说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC13365497/)，RGB 原片需另行申请，不将公开衍生视频视作原片。
- 从 https://zenodo.org/api/records/17935737 保存 record.json，并下载该记录的 dataset_3d_with_angles.json 和 ucophyrehab2_data.jsonl 至仓库同级 data/raw/UCOPhyRehab++/。仓库根目录执行 `.venv/bin/python -m member1.cv.uco_check`。脚本核对两个文件 MD5，仅用三维文件计算，输出到 data/processed/UCOPhyRehab++/ 的 summary.csv 与 sequences.csv。
- 后续若取得配对原片，先确认许可、帧率和关节映射，再按第 13 项方法评估。当前分数不可合并进第 13 项。
