# A1-R 人体复现说明

从已审计的 A0-R 提交 7aac647344e51e025e7e0140cecdec9aa678e0a6 建独立运行目录。只训练两个人体网络。策略输出 26 路兴奋，价值网络只在 PPO 更新时参与。原 A0-R 保持禁训。设备只读，双侧请求固定为零。

## 所需输入

本仓库仅含自写实现与方法。另需授权的 v1.4 完整包、A0-R 归档、已校验的第 56 段模型与优化器、旧训练工作区、训练起点及锁定的开发参考。禁止将原始材料加入仓库。首次准备时将本目录的 src、ops 和 protocol.yaml 复制到独立的新工作区。工作区的 checkout 指向上述基准提交，logs/protocol.md 为验收书。环境变量 Z、P、V 依次指向 A0-R 归档、旧训练工作区、v1.4 包。按 A0-R Linux 栈使用 Python 3.12、NumPy 2.2.6、MuJoCo 3.4.0、Torch 2.9.0+cpu。原始判分器来自同一基线。

```sh
python -B ops/prepare.py
cp inputs/lease.json ops/lease.json
python -B src/test_gate.py
python -B src/tasks.py inspect
```

在获授权的两个相同目录副本上分别设置 H=A 和 H=B，沿用已暂停的旧队列。两机 inspect 的指纹需相同。A 机执行以下首条命令，向 B 机同步队列文件后两机执行后两条。

```sh
python -B src/tasks.py roster
python -B src/tasks.py R0
python -B src/recheck.py
```

核对各机 logs/r0.json 无差异、输出合计恰为 72、哈希与模型一致后，将两份 output/R0_baseline 按原始名称合并到新目录 R0_baseline/trajectories。然后执行下列命令。

```sh
python -B src/judge.py R0_baseline/trajectories
python -B src/charts.py
python -B src/movie.py
```

图表和渲染另需 Matplotlib、Pillow、可用的中文字体、imageio-ffmpeg 和离屏图形环境。Mac 的浮点复算仅做诊断。正式结果只读 Linux 原始全精度结果，旧权重的复现断言只用于 R0。独立起点和真人数据不参与本轮。

## R1 和 R2 首轮对照

全部 R0 回合、固定输入、短轨迹复现后运行训练库复核。A 机执行 `python -B src/diagnose.py R1`，B 机执行 `python -B src/diagnose.py R2`。核对两台机器的原评价与单独汇总结果，再由 A 机生成并分配仅含合法训练起点的恢复测试任务。两机执行 `python -B src/runner.py smoke`，确认快照精确恢复。只有隔离测试通过才允许正式训练。

A 机先执行 `python -B src/recovery.py`，两机依据同一匹配实验清单执行 `python -B src/block.py first`。A 机训练恢复及联合组，B 机训练模仿及原 PPO 组。用 `python -B src/after_first.py` 在训练起点复核落地稳定性。课程尚未进入被动穿戴。训练数据、任务回执和环境路径必须从各自已获授权的私有工作区提供。

## R2 承重与周期回报实验

后续候选使用本轮独立调度器。A 机只向 B 机签发无设备阶段的实验授权。两机通过锁定的输入、源码、租期及恢复快照自检后按任务清单运行。B 机从 32 条训练诊断轨迹中选择初态合法且无跌倒和超限的落脚前状态。每个事件冻结整套物理和控制状态，比较 64 个平滑动作残差，保留 8 个精英，共 4 轮。只有脱离搜索后至第 10 秒仍稳定、且膝角与力曲线都改善的分支可用作监督。筛选阈值仅适用于训练示范。开发得分不使用训练判据。

附加周期损失在采样完成后用完整同侧周期计算。它只改变奖励，不改变任何输入或已采样动作。可在授权的副本上执行以下单元测试。最后一条仅检查只读训练课程包装器的质量和惯量，不训练穿戴模型。

```sh
python -B src/test_gate.py
python -B src/test_iteration.py
python -B src/test_mechanics.py
python -B src/wear.py validate-mass
```

完成首轮任务的工作区使用 A 机生成的 service.json。服务器本地入口为 `python -B src/local.py --status` 和 `python -B src/local.py --resume --stop-after A1-R`。暂停只影响本轮，执行 `python -B src/local.py --stop`。正在采样的 rollout 在边界保存，非正常中断则从最近完整边界重采。无设备未通过时拒绝穿戴阶段，已通过检查点必须重新从磁盘载入并通过全量开发复核。禁止自动进入 A2。
