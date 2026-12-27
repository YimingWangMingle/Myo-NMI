# C1 · 双机 Context PPO 复现实验

先阅读 [C1 验收规则](C1_PROTOCOL.md)。本次使用独立工作区。此前已结束的 P0-R 目录、盲测锁和模型均保持只读。实验比较脚本化肌力系数变化对仿真步行的影响，不代表人体疲劳试验。

## 环境和输入

使用 [P0 仿真依赖](REPRODUCE.md)，每台主机配备 8 个 CPU 和 16 GB 内存。两台主机各建独立工作目录，将此分支检出到其中的 `src`，工作目录下另设 `seed`、`results`、`logs`。协调机保留同样的 `src` 和 `seed`，分别把两机资料收进 `Results/A` 和 `Results/B`。在相关主机上将 `H` 设为 A 或 B，将 `C1_BASE_ENV` 指向已有的 P0 环境脚本，提供虚拟环境、`M4R_LITE` 和 `DELIVERY`。共享相同版本的模型、参考动作和起步库。不要把这些输入、控制日志、逐回合轨迹或主机环境脚本加入公开仓库。

历史项目权重见[归档](https://github.com/YimingWangMingle/Myo-NMI/releases/tag/experiments-2026-12-27)。按 weights.csv 中的逻辑路径、附件名和包内条目恢复文件并核对哈希。私有仿真资源和起步库另行提供。

| seed 中的文件 | 来源 |
|---|---|
| champion.npz | P0-R/A/selected/human.npz |
| balanced.npz | P0-R/A/trials/f0397138815d16d1d67b/00184320.npz |
| stable.npz | P0-R/A/trials/45c9f62c7cf633806c74/00167936.npz |
| old-context.pt、old-context.npz | P0/models/selected/context.pt 及配套推理网络 |
| nominal.npz | P0/models/selected/nominal.npz |
| prior.json | 本分支 experiments/P0-R/B/eval/wide-a177dbc7633ecaba9b49/summary.json |

## 运行顺序

所有仿真命令在各自工作目录中执行。长时间任务使用 tmux 并将输出写入独立日志。每台主机同一时刻只运行一个工作池。先在两台机器上分别执行初始化，将之前的 `wide.npz` 和 `blind.npz` 放入 `results/starts`，后者仅用于排除旧来源。保留 P0 的重放校验结果。

```bash
source src/c1env.sh
bash src/build.sh
mkdir -p results/pre/reference_copy/evaluation
cp "$DELIVERY/evaluation/replay.json" results/pre/reference_copy/evaluation/
python -u src/c1prepare.py prepare >logs/passive.log 2>&1
```

A 机生成新起步库后将 `results/starts/c1test.npz` 和同名 JSON 原样同步给 B 机。按此次轮次在 A 机补充两个预选人体模型。分别在两机完成接口、保护、统计和分区测试。

```bash
if [ "$H" = A ]; then
    python -u src/c1prepare.py '[["champion",0,0.86,0.06],["balanced",0,1.13,0.04]]'
fi
python -m unittest test_contract test_p0 test_report test_c1 test_c1score
```

协调机收集两机的 `results/passive` 后执行 `python src/c1human.py`。将选定的 `seed/human.npz` 和 `seed/human.json` 同步给两机。人体未通过开发门槛时，本独立研究只产生探索性结论。设备训练前冻结同一人体。

```bash
python -u src/c1train.py 3 >logs/initial.log 2>&1
if [ "$H" = A ]; then
    python -u src/c1dev.py calibration >logs/calibration.log 2>&1
    python -u src/c1train.py 6 >logs/continuation.log 2>&1
fi
```

PPO 继续使用两层全连接网络、6 维输入、两路有界动作及原有执行器保护。先按 0.05 的新输入尺度换算原策略和价值网络第一层权重，防止初始输出突变。首次迁移时重置优化器。之后每段恢复两个优化器和随机数状态，用新的分段种子初始化环境采样器。每段 32,768 步，在 30、60、90 秒时域上依次训练，后续段保持 90 秒。训练强度分布包含两侧独立采样，测试仍使用原始脚本。A 和 B 的学习率、探索标准差、负担权重与前进奖励见 [c1train.py](c1train.py)。在已完整写入的阶段边界上，可用同一终止阶段编号恢复，已核验的阶段自动跳过。中途异常要保留未完成记录并复核实际已消耗的预算。

收集两机的 `results/train` 和 A 的 `results/calibration` 后，协调机执行 `python src/c1dev.py select`。将生成的 `seed/decision.json`、`seed/revised.pt` 和 `seed/revised.npz` 同步至两机。禁止根据最终结果更换候选。

```bash
python src/c1verify.py weights
python src/c1test.py prepare
if [ "$H" = A ]; then
    python src/c1dev.py controls
else
    python src/c1dev.py references
fi
```

收集开发结果和锁文件。在协调机执行 `python src/c1verify.py Results`。核对 A 和 B 的 `results/c1.lock` 逐字节相同，将本次核对得到的 SHA-256 设为 `LOCK_SHA`。锁包含实际使用的代码、输入、设备权重、起点和分工。A 机处理 20 个起点，B 机处理 10 个起点，每个起点的 8 种条件均由同一主机完成。

```bash
python -u src/c1test.py run --lock "$LOCK_SHA" >logs/final.log 2>&1
python src/c1archive.py create
```

按原相对路径备份两机的 `seed`、`logs`、`results` 和 `archive.json`。验证全部数据，再从已核验的清单计算成对结果。下列命令在协调机运行。

```bash
python src/c1archive.py verify Results/A Results/B
python src/c1score.py Results report
python src/c1response.py Results report/response.json
```

`conditions.csv` 给出八组指标，`paired.csv` 包含配对数、降低率和区间，`episodes.csv` 保留全部回合。信号审计在同一批关节状态上重算原策略和新策略的单步请求力矩，独立于闭环减负检验。重现该轮次需要保留原有私有输入。重新运行会生成新的锁，不应用新锁覆盖本轮数据。
