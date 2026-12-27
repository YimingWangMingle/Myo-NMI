# C2 双机复现

验收条件和选模规则见 [C2_PROTOCOL.md](C2_PROTOCOL.md)，预算、种子、输入摘要见 [C2.json](C2.json)。C2 从 C1 的 `cb1801c` 继续。本文描述本轮已执行的开发流程。设备训练和正式评估取决于人体资格。残差函数的单元测试不能充当训练或验收结果。

## 准备

每台服务器使用独立目录，将本分支置于 `src`，在同级创建 `seed`、`results/starts`、`logs`。运行环境沿用 [P0](REPRODUCE.md) 和 [C1](C1_REPRODUCE.md)，需要原有仿真资源、Python 环境、OSMesa、ffmpeg、ffprobe、tmux 和 C++ 编译器。公开仓库不包含本轮私有归档。

在各自的任务根目录设置主机角色 `export H=A` 或 `export H=B`。用 `C1_BASE_ENV` 指向原有仿真环境文件，用 `PREVIOUS_C1` 指向只读的 C1 工作目录，包含 `results/c1.lock`。环境继承 `M4R_LITE` 和 `DELIVERY`，后者需提供原始模型及起步库。不要在原有实验目录内运行 C2。

| seed 输入 | 来源 |
|---|---|
| human.pt、human.npz | C1 在用人体及对应训练检查点，151552 步 |
| p0.pt、p0.npz | P0 穿戴人体，118784 步 |
| generator.npz | 原始起步生成器，对应 DELIVERY 中的 models/human.npz |
| context.pt、context.npz | C1 入选 revised 模型 |
| nominal.pt、nominal.npz、original-context.pt、original-context.npz | 历史 Nominal 和原 Context |
| wide.npz、blind.npz | 既有 24 个开发起点，旧盲测库仅用于排除来源 |
| c1.lock、c1test.json | C1 锁及已用来源清单 |

将 wide.npz 和 blind.npz 也复制到 `results/starts`。先对照 C2.json 验证哈希。每台按进程 CPU 亲和性和可用配额检测并发数，本轮两台各 8 个工作进程。数值库线程和渲染库内部线程均限制为 1。复现原 4096 步批次采用每个进程 512 步。

## 执行顺序

以下为本轮各命令的阶段入口。带有 `background` 的阶段通过 tmux 运行，退出状态写入 `logs/*.exit`。后续阶段先确认依赖任务的退出码为 0。原预算时钟写入 C2.json，到期后任务停止保护保持生效。将来重跑需要在独立目录另行登记授权预算和时间，保留原始配置及其指纹。读取归档不需训练。

两台各自初始化，检查测试结果后再开始生成。

```bash
source src/c2env.sh
bash src/build.sh
bash src/c2run.sh preflight
bash src/c2run.sh prepare background
```

1. A 生成并封存正式候选及挑战库，执行 Passive、Bare 和换人诊断。B 生成 96 个训练起点。B 把 `results/starts/train.{npz,json,rules}` 经协调机原样同步给 A。A 把 `results/diagnostics/baseline/summary.json` 同步给 B。校验两台 inputs.json、训练库和开发库的摘要。
2. A 运行 `bash src/c2run.sh partition`，验证来源、状态和跨步片段无重复，再运行 `bash src/c2run.sh train background`。B 先运行 `bash src/c2run.sh probes background`，结束后按同样方式启动 train。每台一次只开一个完整仿真池。
3. train 按奇偶编号各执行至多八个块。每块独立记录优化器、种子、更新统计和完整开发评估。中断时重新运行该阶段，读取已落盘结果及每 16384 步的恢复点。恢复训练会重建采样器，不能保证与未中断的后续采样逐帧相同。已完成的块不重复计步。
4. A 依次运行 `bash src/c2run.sh history background` 和 `bash src/c2run.sh reference background`。前者只改变接管时的路径记忆，后者只重放旧策略在 dev 序号 00 的行为。两者均不参与选模。
5. 把 B 的 `results/arms/B` 原样同步到 A 同名目录。A 执行 `bash src/c2run.sh merge background`。合并按预登记顺序决定是否回退。若入选人体改变则重做分支验证。未达标时只选取按跌倒时刻排序的中位失败案例进行回放，保持正式库封存。达到首道门槛时仍须完成扰动复核，入口本身不授予正式测试资格。
6. 本轮未通过人体资格。分别在两台用 `bash src/c2run.sh audit` 核验开发结果，关闭写日志的任务后以前台方式运行 `bash src/c2run.sh archive`。将各自的 `archive.json`、`seed`、`results`、`logs` 复制至协调机 `Results/A` 和 `Results/B`，运行下列命令，然后与两机输出核对清单 SHA-256。

```bash
python src/c1archive.py verify Results/A Results/B
```

## 读数口径

- 90 秒相当于 4500 个控制周期，每个周期包含 24 个物理子步。历史接口中的 1.25 是原始初速初始化和人体策略的条件特征。速度奖励及验收仍以 0.90 m/s 为准。
- 人体训练以 8、25、90 秒混合时域采样。训练源内按六个相位的失败比例调整抽样，开发始终覆盖全部 24 个起点。保留 6 起点的快速检查记录，不以它取代开发门槛。
- 辅助探针先被动运行 0.1 秒。分支前核对同输入的 15 步重放，随后各分支闭环执行 4 秒肌力渐变和 8 秒保持。条件表及统一方案仅由训练源确定。短测全窗按 12 秒判定，分窗对比还要求本窗速度差不超过 0.03 m/s。
- 热图以零力矩为参照。配对图比较分肌力方案与统一方案。正值代表每前进一米的人体激活平方积分变小。每种条件单独以来源为单位配对。图中未满 10 对的结果无确认性区间。
- 绑带髋部力矩由约束力和力臂投影获得，包含被动传力。净功率由髋部力矩乘对应角速度后双侧求和。它与肌肉激活成本、代谢功率是不同量。
- 会议片使用同一开发起点的连续状态，以 OSMesa 离线渲染并按 25 fps 编码。每两步取一帧，终止后保留该组最后状态及终止时间。30 秒版从完整片的第 750 至 1499 帧连续截取，结果栏给出全程结局。
