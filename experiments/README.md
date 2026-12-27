# Myo-NMI 实验报告与权重

[下载全部发布文件](https://github.com/YimingWangMingle/Myo-NMI/releases/tag/experiments-2026-12-27) · [各阶段入选模型](https://github.com/YimingWangMingle/Myo-NMI/releases/download/experiments-2026-12-27/models-by-stage.zip) · [完整报告包](https://github.com/YimingWangMingle/Myo-NMI/releases/download/experiments-2026-12-27/reports-all.zip) · [文件校验值](SHA256SUMS)

## 实验记录

| 阶段 | 主要结果 | 报告 |
|---|---|---|
| M4r-V2 | 恢复 90 秒连续行走。按该阶段判据，独立评估通过 15/30。 | [恢复报告](M4r-V2/RESULTS.md) · [实验进度](M4r-V2/实验进度.md) |
| P0 | 比较未穿戴、被动穿戴、Nominal、Context 和动态肌力条件，记录侧移和成对负担指标。 | [实验报告](P0/RESULTS.md) · [汇总表](P0/evaluation/summary.csv) · [配对比较](P0/evaluation/contrast.csv) |
| P0-R | 被动穿戴在 24 个开发起点中严格通过 11 个、跌倒 13 次。未开启独立盲测，尚未验证减负。 | [实验报告](P0-R/RESULTS.md) · [同起点对比](P0-R/wide-paired.csv) · [A 机](P0-R/A/MORNING_REPORT.md) · [B 机](P0-R/B/MORNING_REPORT.md) |

各阶段的起点划分、判据和实验条件不同。报告中的演示回合、开发集筛选和独立评估应分开解读。试验只涉及仿真。

## 下载与查找

- 只需使用入选模型时，下载 [models-by-stage.zip](https://github.com/YimingWangMingle/Myo-NMI/releases/download/experiments-2026-12-27/models-by-stage.zip)。包含三个阶段各自的 Human、Nominal 和 Context，每个模型提供训练检查点 `.pt` 和推理参数 `.npz`。沿用的权重在各阶段目录中各保留一份。
- 需要特定步数时，在[权重索引](weights.csv)按阶段、试验编号、步数或 SHA-256 检索。按 `asset` 下载对应 ZIP，并在包内找到 `entry`。多个逻辑路径可能对应同一文件。[别名表](https://github.com/YimingWangMingle/Myo-NMI/releases/download/experiments-2026-12-27/aliases.csv)将 `best` 和 `latest` 映射到保存时的实际文件。
- 下载 [reports-all.zip](https://github.com/YimingWangMingle/Myo-NMI/releases/download/experiments-2026-12-27/reports-all.zip) 获取完整的脱敏报告、各次试验的筛选与评估指标、失败记录及图表。[报告清单](https://github.com/YimingWangMingle/Myo-NMI/releases/download/experiments-2026-12-27/reports.csv)包含包内路径、字节数和 SHA-256。网页目录保留主要报告和汇总表。
- 原始轨迹、起步库、训练日志、视频和第三方预训练包未包括在本次发布中。[复现说明](../REPRODUCE.md)列出实验所需的额外输入。

## 完整性与范围

共有 1,633 条权重路径。按内容去重后，734 个训练检查点和 729 个推理文件分别存于 39 个可独立解压的 `weights-*.zip`。其中 `weights-selected.zip` 仅存入选模型的唯一副本，`models-by-stage.zip` 另按阶段补齐重用文件。完整下载所有 `weights-*.zip` 即可覆盖全部 1,463 个不同文件。

训练和推理文件数量不完全相同。5 个独有的热启动检查点仅保存了 `.pt`。P0 的一次中断在第 20,480 步仅留下推理文件，其内容与恢复训练目录内的同一步数推理文件相同，两个路径均列入索引。其余重复文件按内容去重。未从推理权重推算或补造优化器状态。

`SHA256SUMS` 对应 Release 中的下载文件。将发布附件放在同一目录后，在该目录执行以下命令。只下载部分文件时可比照对应条目单独核验。

```sh
shasum -a 256 -c SHA256SUMS
```
