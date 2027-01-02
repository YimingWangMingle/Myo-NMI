# A1-R 人体复现说明

从已审计的 A0-R 提交 7aac647344e51e025e7e0140cecdec9aa678e0a6 建独立运行目录。只训练两个人体网络。策略输出 26 路兴奋，价值网络只在 PPO 更新时参与。原 A0-R 保持禁训。设备只读，双侧请求固定为零。

## 执行位置与断点

本项目只允许服务器 A、B 执行计算。Mac 只负责编辑、SSH 调度与监控、查看结果、备份及传输完整性核验。任何测试、搜索、数据处理、图表、解码、打包和归档验证也必须在已登记的服务器执行。遇到断连时先核对远端任务和互斥锁，禁止本地补算。禁止把角色字符串当成主机认证。

续跑时从已验证的私有运行目录及两台机器的预检清单开始。由操作者经各自可信 SSH 通道逐台核实机器、运行目录、CPU 分配、输入锁与授权截止时间。每台机器的私有登记文件 ops/compute-pins.json 绑定同一运行编号、输入摘要及两个不同的主机指纹，权限限所有者写。切换实例、重启或变更目录后必须重新核验。计算前在对应主机运行 `python -B src/host_gate.py "$H"` 和 `python -B src/test_hosts.py`。本库不附带主机登记和私有输入。历史源码仅用于核对已归档数据的生成者，保存于私有工作目录 work/legacy-locked/src，不在该目录执行程序。

## 所需输入

本仓库仅含自写实现与方法。另需授权的 v1.4 完整包、A0-R 归档、已校验的第 56 段模型与优化器、旧训练工作区、训练起点及锁定的开发参考。禁止将原始材料加入仓库。首次准备时将本目录的 src、ops 和 protocol.yaml 复制到独立的新工作区。工作区的 checkout 指向上述基准提交，logs/protocol.md 为验收书。环境变量 Z、P、V 依次指向 A0-R 归档、旧训练工作区、v1.4 包。按 A0-R Linux 栈使用 Python 3.12、NumPy 2.2.6、MuJoCo 3.4.0、Torch 2.9.0+cpu。原始判分器来自同一基线。

```sh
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

图表和渲染另需 Matplotlib、Pillow、可用的中文字体、系统 FFmpeg 和 ffprobe 和离屏图形环境。正式结果只读 Linux 原始全精度结果，旧权重的复现断言只用于 R0。独立起点和真人数据不参与本轮。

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

### 整步周期与恢复补验

先验证服务器的 v1.4 接入、96 个训练初态的完整性和双机运动学一致性，保留原队列及完成的候选。A 机可用 `python -B src/idle.py authorize` 签发训练起点滚动搜索，用 `python -B src/stride_run.py issue` 签发整步周期实验，用 `python -B src/observer.py issue` 签发训练库独立回放。每次同步对应的队列文件后，在两端使用相应入口。新旧调度程序仅在完整候选边界交接。使用 `python -B src/resume_human.py --resume --stop-after A1-R` 恢复所在阶段。

额外单测为 `python -B src/test_stride.py`。步相拟合只在训练时构建最后一层权重的低维搜索方向。模拟器只接受原 67 维观测和 26 路肌肉兴奋。搜索始终在训练初态进行。训练库内再留 6 个普通与 2 个困难起点比较候选，无法改善时保留原策略。优化器继承父策略 Adam 状态。实际 PPO 批次全部重新采集。训练库内留出的起点不具有正式独立测试意义。

### 承重响应诊断

在 授权服务器 用 `python -B src/moments.py inputs/policy/latest.npz` 记录固定训练起点的膝关节力矩，用 `python -B src/test_response.py` 检验初态、输出层与物理一致性。力臂只用于测量。在 A 机的 `exchange/stride` 私有目录中按原名放入 B 机第 4、5、7 个周期候选的冻结权重、训练配置与完整评估摘要。三次源 SHA 必须与 授权服务器 备份相符。这些权重不再计入 A 机的新增训练步数。

先在 A 机运行 `python -B src/response_run.py issue` 核对来源与训练许可，再运行 `python -B src/response_run.py`。旧策略完成当前候选后再交接。新搜索以原观测拟合承重相关的策略参数变化方向，不给策略增加相位、辅助输入或接管。使用 `python -B src/restore_response.py --resume --stop-after A1-R` 恢复本轮。B 机继续独立的整步周期实验。

### 减小踝角超限与步频回归

用 `python -B src/test_reserve.py`、`python -B src/test_ordinary.py`、`python -B src/test_tempo.py` 和 `python -B src/reserve_bridge.py test` 核对前向等价、训练与回归起点隔离、协方差、进程池任务序列化与原始物理状态。搜索只针对人体网络。训练用投影在进入 PPO 前折入权重，不在开发回放中调用。

A 机的恢复对照基于合法训练起点体检结果。使用 `src/balance_run.py issue`、`src/reserve_bridge.py issue` 对应的 A 机许可。首次启动用 `python -B src/reserve_bridge.py`，其中保留已完成搜索分支的确定性恢复检查。普通起点横移变大时，A 机已完成对照可用 `python -B src/retain_service.py issue` 发放后续任务并以同名入口执行。B 机以已核验的 A 机第 24、26、28 个整步实验模型作父策略，分别读取 `exchange/tempo` 中的配置和 SHA。A 机签发 `src/tempo_run.py issue`，B 机用 `python -B src/tempo_run.py` 执行。相应的任一恢复命令只接受 `--resume --stop-after A1-R`，需具备已签发队列及原运行档案。

### 预测踝角与整周期拟合

仅从当前父策略的合法训练回放生成短期踝角标签。运行 `python -B src/test_forecast.py` 和 `python -B src/test_bilateral.py` 核对原始观测顺序、坐标轴、左右特征变换、零变化等价及训练数据隔离。A 机用 `python -B src/forecast_run.py issue` 发放任务，再执行同一入口。已有 A33 到 A35 的训练覆盖诊断后，再用 `python -B src/bilateral_run.py issue` 和 `python -B src/bilateral_run.py` 启动双侧对照。两侧特征上的惩罚只影响网络训练的回归系数。镜像没有进入仿真初态、示范和 PPO 批次。

本版交接期间的补位入口已改为 `handover_audit.py`，修复原有模块名冲突。先用 `python -B src/test_handover.py` 验证待交接和无待交接两条路径。旧许可保留历史源码摘要，不能在运行中替换已签发文件。复现新任务时新开隔离目录并重新核对来源。

两台机器均用 `python -B src/test_wave.py` 验证按侧计算的误差与原始误差、受约束的拟合更新、训练起点和单进程等价性。A 机用 `python -B src/wave_run.py issue` 发放后传给 B 机。B 机以 `python -B src/wave_run.py` 接续，完成前三个协方差对照后评估按双侧有符号误差拟合的参数更新。每个候选一律重新采样 PPO，并按原始判据复核。

### 训练中的起步覆盖与整步周期搜索

在 A 机用 `python -B src/test_stability.py` 核验短回合重置、正常截断与恢复的一致性。基于已经完成的 A37、A40 回放，运行 `python -B src/stability.py issue`，然后执行 `python -B src/stability.py`。只改变各路训练回合的时间上限与短回合起点抽样，策略输入不含时间上限或起点编号。配置的 `practice` 字段记录每路训练的秒数。计入回合的控制帧都由相应时刻的策略重新采样。

后续对照从已核验的 A49 和 B19 分别继续。两机的私有 `exchange/contact` 中各放两份配置、训练记录、可恢复断点、推理权重、校验文件和完整汇总。用 `python -B src/test_contact_fit.py` 检查动作变化约束、不同策略的参数隔离、训练内筛查和进程池可用性。A 机执行 `python -B src/contact_run.py issue`，核验并转交许可后，两机分别执行 `python -B src/contact_run.py`。可用同名入口加 `--resume --stop-after A1-R` 续跑。10 秒训练起点诊断队列清空后，空余的核可继续做 30 秒接触和横移诊断。诊断不参与开发验收或 PPO 采样。验证过的单项结果不能跨策略拼合。

### 伸膝肌指令与双腿载荷交接

按顺序检查两套入口。先在两台机器上运行 `python -B src/test_excitation.py`。A 机在原接触搜索许可仍有效时执行 `python -B src/finite_run.py issue`，核对同一份许可后分发给 B 机并分别执行 `python -B src/finite_run.py`。训练轨迹上计算肌肉兴奋量的有限变化，再投影到原有网络最后一层。仅在已完成训练周期上拟合方向。预测时不调用相位估计器，不输入其他起点的状态。

在本机已完成核验的训练模型上，`python -B src/support_profile.py cycle-A-00049 cycle-B-00019` 可复现两个模型的载荷交接诊断。最初 5 个普通训练起点用于相位分析。`python -B src/transfer_basis.py cycle-B-00019 cycle-A-00049` 用前 6 个普通训练起点拟合方向，另用 3 个普通训练起点做正负扰动。两组诊断单列，仅用于提出假设。

两机执行 `python -B src/test_transfer.py`，A 机运行 `python -B src/transfer_run.py issue` 并核对和转发许可。两机执行 `python -B src/transfer_run.py`，从已完成的候选边界交接。训练内搜索使用分开的 57 个普通起点、10 个普通和 4 个困难筛查起点、10 个普通和 8 个困难保留起点。每代系数、起点、波形、原始失败和校验摘要保留在私有实验目录。重新采样 PPO 的每一份主候选都接受同一套 24 起点全程开发评估。两种入口都支持追加 `--resume --stop-after A1-R` 恢复。

### 离地间隙与肌肉力臂

用 `python -B src/packet_audit.py` 比较单进程和进程池的训练动作、轨迹与同一份权重的数组布局。再用 `python -B src/training_buffer.py` 检查逐字节相同的 64 字节对齐副本。官方评估仍然直接加载磁盘权重，按原流程在 Linux 上计分。

用 `python -B src/test_guarded.py` 检查短暂离地、假事件、额外运动学计算、动态补位和多进程精确一致性。A 机在前序训练许可仍有效时执行 `python -B src/guarded_run.py issue`，核对并转交许可后，两台机器分别执行 `python -B src/guarded_run.py`。使用同一策略自己的训练初段响应作约束，并在离地后用独立的运动学缓存检查脚趾网格最低点。结束当前候选才会交接。

运行 `python -B src/test_axis.py` 检查肌肉主动和被动力、原模型约束的切向投影、兴奋增量边界、策略零变化与进程池。A 机通过 `python -B src/axis_run.py issue` 签发许可并核对后传给另一机器。两机分别运行 `python -B src/axis_run.py`。从原始训练姿态计算等长肌肉增益，构造 16 个时相与关节组合的兴奋变化方向。每个方向都只作用于人体网络参数。真实效果由原始环境中的闭环轨迹决定。上述两种入口都支持追加 `--resume --stop-after A1-R` 续跑。

本机诊断可运行 `python -B src/contact_events.py cycle-A-00079 cycle-A-00083 cycle-B-00027`、`python -B src/muscle_axis.py cycle-A-00079 cycle-A-00083` 和 `python -B src/axis_basis.py cycle-A-00079 cycle-A-00083`。第一项只读分析已经结束的开发回放。后两项只运行普通训练起点。训练服务不读回放诊断的起点状态或逐起点信号。

### 成对的肌肉响应试验

先按上一节获得双机轴向试验许可。执行 `python -B src/test_pulses.py`，检查分组隔离、完整状态复制、原动作精度、零脉冲复现和成对响应拟合。A 机通过 `python -B src/pulse_run.py issue` 核验旧许可并签发后续许可。在将同一份 `queue/pulses.json` 分发给 B 机后，分别运行 `python -B src/pulse_run.py`。单机只在上一轮完整评估后接手，支持追加 `--resume --stop-after A1-R`。原 A0-R 入口保持禁训。

每个候选先从打乱的普通训练起点中取前 16 个，和训练内部的筛查及保留组互斥。挑选有完整同侧步态周期的自然触地，复制包含滤波器与积分器在内的状态。对每个样本核验未扰动时 41 个控制帧的双脚受力。对双侧各 11 路肌肉在 6 个时刻执行正负三角脉冲。每个样本共 265 个分支。作用位置仅限肌肉兴奋，完整保存未满足响应窗口的试验。估计 10 个组合响应，加上 12 个持续作用的对照方向。只在父模型轨迹上拟合输出层变化，所有参数候选从合法原始起点回放。成对估计只负责提出参数，最终保留者仍需新采样 PPO 和独立的原始开发评估。设备控制、验收规则和输入输出语义不变。

`search/impulses.json` 记录响应库的独立物理子步和核时，`search/summary.json` 单列后续搜索。两者均与 PPO 步数分开。本机额外的敏感性诊断执行 `python -B src/strike_probe.py cycle-A-00079 cycle-A-00085`，再运行 `python -B src/response_dictionary.py cycle-A-00079 cycle-A-00085`。只使用普通训练起点。图中每组 6 个事件不用于宣称统计显著性或独立人体有效性。

### 支撑期持续兴奋对照

在成对响应实验后运行 `python -B src/test_stance.py`。先核验无干预时受力、动作、轨迹精确一致，再核验成对扰动的边界、风险筛查和数据角色。A 机用 `python -B src/stance_run.py issue` 签发本组许可。分发经核验的 `queue/stance.json` 后运行 `python -B src/test_stance_contract.py`。再由 A 机签发 `python -B src/stance_bridge.py issue` 并分发 `queue/sustained.json`。双机分别运行 `python -B src/stance_bridge.py` 或用相同入口追加 `--resume --stop-after A1-R`。所有候选均接受原始的完整评估。

在有本地模型副本的环境，分别用 `python -B src/hold_probe.py cycle-A-00085 cycle-A-00079`、`python -B src/stance_teacher.py cycle-A-00079 cycle-A-00085` 和 `python -B src/stance_basis.py cycle-A-00079 cycle-A-00085` 检查单次、连续和拟合后的作用。第一项是原始触地附近的离线干预诊断。第二项只用已经发生的接触安排后续肌肉兴奋，不会将失败的轨迹用作示范。第三项及服务器搜索通过原人体网络的同一输出层产生动作，正式回放没有计时器或干预程序。开发起点完全不进入上述试验。

运行中的已签名版本保留原始文件，在配置送入 PPO 前把许可摘要转入 `stance_ticket`，确认 `stance` 是原始奖励系数 0.25。公开版本在构造配置时直接使用分开的字段，保留修复入口并再次验证。新部署需按发布代码重新核对完整哈希链和签发许可。不能在运行中直接替换已签名模块。

### 从训练内备选参数继续

先用 `python -B src/test_anchor.py` 核验分区、训练内排名、冻结前四个张量、成对估计和回滚。A 机执行 `python -B src/anchor_run.py issue`，双机核对并分发 `queue/anchor.json`。两端的启动入口为 `python -B src/anchor_run.py`，同样支持追加 `--resume --stop-after A1-R`。

旧搜索只读取训练起点记录。核对父策略、原选中参数、备选参数矩阵、完整验证批次和轨迹摘要。旧备选只在原父网络的输出层重新生成。对实际步态重新计算时相方向和动作变化范围。首轮直接从旧备选或原始回滚父策略开始。每个新候选以相同 PPO 步数训练后单独评估。使用 `python -B src/alternative.py cycle-A-00108 cycle-A-00114 cycle-B-00041` 复现 普通训练库的配对比较，新测结果和历史平台分开记账。

### 偏置与时相的配对试验

在 授权服务器 的对应运行目录执行 `python -B src/tonus.py cycle-A-00116 cycle-B-00041` 可复现单肌与多肌偏置诊断。训练中用新采样评估正负两个方向，保留速度、侧移和全足地面力等误差，不移动原始触地事件。验证过的初始化只替换最后两个输出张量。后续 PPO 从头采集当前批次。

两端运行 `python -B src/test_tone.py`。通过后由 A 端执行 `python -B src/tone_run.py issue` 并核对分发 `queue/tone.json`，两端以 `python -B src/tone_run.py` 启动。中断时可追加 `--resume --stop-after A1-R`。不在未通过 Bare 验收时加载穿戴适应任务。

### 双脚负荷转移

在有对应父模型的 授权服务器 运行目录依次执行 `python -B src/paired_loading.py cycle-A-00121 cycle-B-00043` 与 `python -B src/exchange_basis.py cycle-A-00121 cycle-B-00043`。保存短窗零扰动回放和所有提案后的局部测量。每个起点的状态仅来自普通训练库。筛选结果只用于搜索网络改变的方向，不用于直接控制仿真。生成的私有文件 `queue/paired-loading.json` 需在两端校验一致，并与对应父策略核对。

运行 `python -B src/test_exchange.py`。通过后由 A 端执行 `python -B src/exchange_run.py issue`，核验并分发 `queue/exchange.json`。两端入口为 `python -B src/exchange_run.py`，恢复时追加 `--resume --stop-after A1-R`。未通过 Bare 验收禁止穿戴适应。

### 固定起点组与逐肌变化

运行 `python -B src/unseen_probe.py A120-13-32 A117-13-29 B44-9-20 A84-29-21 B34-38-13 B36-44-19`，使用对应私有运行记录还原所选训练参数，在另外十例核对。跨节点引入的父网络按已核验的模型摘要查找。使用 `python -B src/field_preview.py cycle-A-00121 cycle-B-00043` 复查单组搜索与十例短走。

两端运行 `python -B src/test_consistent.py`。通过后由 A 端执行 `python -B src/consistent_run.py issue`，核验并分发 `queue/consistent.json`。两端用 `python -B src/consistent_run.py` 启动，中断恢复追加 `--resume --stop-after A1-R`。更新均在合法训练起点执行，开发起点只做确定性评估和选模。

### 重新生成恢复示范与延迟回报

首批八份候选到齐后，执行 `python -B src/learn_trace.py cycle-A-001{49..56}`。独立核对命令为 `python -B src/trace_review.py`。这两项只使用 授权服务器 上已核验的训练权重与训练起点。

按既有私有记录运行 `python -B src/recovery_replay.py cycle-A-00134 cycle-A-00136 cycle-B-00043` 及 `python -B src/load_credit.py cycle-B-00043 cycle-A-00134`。依次用 `python -B src/refresh_library.py cycle-A-00136`、`python -B src/refresh_fit.py cycle-A-00136` 复查短时引导与自主运行，所有轨迹来自训练库。

两端运行 `python -B src/test_renew.py` 后，A 机执行 `python -B src/renew_run.py issue`，核验并分发 `queue/renew.json`。两端用 `python -B src/renew_run.py` 启动，中断恢复追加 `--resume --stop-after A1-R`。两机均沿用原判据。A 机短时恢复搜索和行为克隆的监督数据与 PPO 经验分开，B 机仅在采样结束后调整回报。

### 四次换重与三层权重调整

在已有私有记录的 授权服务器 目录，从 `src/sequence_probe.py`、`src/sequence_event.py` 到 `src/deep_basis.py` 依次执行，各自使用相同的两个位置参数 `cycle-A-00136 cycle-B-00043`。训练诊断只做算法比较，不传输短窗动作作为监督。

两端运行 `python -B src/test_deep.py`，通过后由 A 机执行 `python -B src/deep_run.py issue`，核验并分发 `queue/deep.json`。两端入口为 `python -B src/deep_run.py`，中断恢复追加 `--resume --stop-after A1-R`。每次均验证父网络摘要、合法训练分组、实际使用的各层权重及训练和验收阶段边界。

### 保持速度和方向的局部搜索

从已核验的父网络执行 `python -B src/tangent_fit.py cycle-A-00154 cycle-B-00055`，使用新的私有诊断目录。双机先执行 `python -B src/test_tangent.py`，A 机执行 `python -B src/tangent_run.py issue`，核验并分发 `queue/tangent.json`。确认上一轮完成后，两机入口为 `python -B src/tangent_run.py`，恢复追加 `--resume --stop-after A1-R`。复用已锁定三层网络、动作与观测顺序及全量开发判据。每轮重新测量动作改变对连续训练回合的影响。

### 支撑中段的实测限位反力矩

在已核验的私有工作目录依次执行 `src/yield_profile.py`、`src/knee_feedback.py`、`src/limit_budget.py`、`src/foot_moment.py` 和 `src/moment_probe.py`，均用 `python -B` 运行并传入 `cycle-A-00154 cycle-B-00055`。先执行 `python -B src/test_moment.py` 核对每个接触力矩、限位力矩和训练回放的一致性。两端通过后由 A 机执行 `python -B src/moment_run.py issue`，核验并分发 `queue/moment.json`。两端入口为 `python -B src/moment_run.py`，恢复追加 `--resume --stop-after A1-R`。不更新物理参数。

### 同一初始网络的动作保持对照

使用完成且已核验的候选目录和训练清单，在 授权服务器 上运行 `python -B src/policy_drift.py`，用 `python -B src/retention_review.py check` 重算训练筛查计数。两机均通过 `python -B src/test_retention.py` 后，由 A 机执行 `python -B src/retention_run.py issue`，核对并分发 `queue/retention-ppo.json`。两机均用 `python -B src/retention_run.py` 接续，恢复时追加 `--resume --stop-after A1-R`。训练内筛查成功的轨迹仅用于动作保持项。已在对照中计算的搜索预算不会再次累计。

### 双足换重与前进速度

在私有环境运行 `python -B src/share_window.py`，参数为已授权的七人开发参考目录。程序仅按锁定的开发清单读取并核对记录。用 `contact_grid.foot_reference()` 将汇总窗口保存为 `queue/sharing-reference.json`，两台机器都要核对摘要。授权服务器 诊断用 `python -B src/support_archive.py`。两机运行 `python -B src/test_grid.py` 后，由 A 机执行 `python -B src/grid_run.py issue`，核验并分发 `queue/grid.json`。两机运行 `python -B src/grid_run.py`，恢复时追加 `--resume --stop-after A1-R`。辅助指标只用于训练，未改变事件检测与原始判分。

### 落地冲击与动作迁移

在已登记的服务器上依次运行 `python -B src/impact_speed.py` 与 `python -B src/reference_impact.py`。后者的参数为已授权的开发参考目录。依次运行 src 中的 native_control、impact_release、impact_basis、impact_pilot 四个 Python 脚本。将私有的 impact-source.json 和 impact-records.npz 同步至两机的 queue 目录。在两台机器上先验证训练起点及两个输入文件的摘要，再运行 `python -B src/test_impact.py`。由 A 运行 `python -B src/impact_run.py issue` 后分发授权文件。两机运行 `python -B src/impact_run.py`，恢复时追加 `--resume --stop-after A1-R`。临时内存只用于新评估的写出。没有双份校验回执时，全部轨迹保留在计算端。通过验收的策略始终在原机完整落盘。

交付分析在 B 机独立运行目录中使用 `python -B src/landing_impact_review.py check`。早期第四轮的 `impact_review.py` 保持独立。跨版本核对使用原始任务票据绑定的源码摘要。Mac 不参与诊断和报告生成。

B 机上的后台复核并行度试验使用 `python -B src/test_audit_slots.py` 和 `python -B src/audit_slots.py inspect` 先核对进程身份。只有独立的训练库复核进程池且调度级别为 SCHED_IDLE 时才允许调整。用 `python -B src/audit_slots.py pilot` 保存观察记录，退出后自动恢复。再从同一批次的实际训练搜索记录和 CPU 日志运行 `chrt --idle 0 python -B src/check_audit_slots.py`。本次对照使用 B74 的原始批次和日志。生产监控入口是 `python -B src/audit_slots.py watch`，使用独占锁，不改变主训练核集。

### 连续落地、步速与独立复核

仅在两台核实过的工作机运行。用原始训练起点、七人开发参考和已通过验证的无设备父模型生成拟合依据。原诊断采用 `src/joint_response.py`，恢复时必须核对输入锁、已保存的提议、执行机、恢复批次与新的随机数种子。原平台只保留提议，禁止把跨平台分数合并。正式开发起点评估只在完成整段 PPO 后用单份策略进行。

先依次运行 `python -B src/test_joint.py` 和 `python -B src/test_joint_account.py`。A 机执行 `python -B src/joint_run.py issue`，核对并同步 joint 票据。新运行使用当前版的落盘记录汇总，双机均用 `python -B src/joint_run.py`，恢复时追加 `--resume --stop-after A1-R`。交接必须在旧试验完成后进行，仍只训练人体。

本次运行另有保留旧票据的步数统计修订。锁定时的源码副本保存在私有的 work/ticket-source/src，用于对照先前票据，不得从该目录执行程序。A 机先用 `python -B src/joint_account.py issue` 授权修订并在两机同步修订票据。只有落盘复核全部存在、尚未启动 PPO 的同一错误，才可用 `python -B src/joint_account.py check` 核对原文件。之后按修订入口 `python -B src/joint_account.py --resume --stop-after A1-R` 继续。B 机原进程的交接由 `src/joint_boundary.py` 在当前候选结束后进行。保持原训练数据与预算、网络结构及开发判分不变。

### 同起点比较与双侧承重

Mac 始终只编辑、调度、监控和接收备份。下述计算和测试均在经授权且已登记的 Linux 服务器上运行。派发前验证实际主机、输入锁、授权期限和当前任务。保留 A1-R 范围及第 56 段人体起点。

在合法训练起点核验左右脚的垂直受力，用 `src/force_modes.py` 分解误差，用 `src/repeated_exchange.py` 评估连续承重，按 `src/paired_replay.py` 复核候选选择。筛查对同一批起点比较原始中位数、共同成功起点的中位数和逐起点差值中位数。只有三种比较结果一致，且安全、恢复表现不退化，才采用候选。保留此前试验结果，不将训练库对照计入开发验收。

两机用 `python -B` 运行 `src/test_force_modes.py`、`src/test_paired.py`、`src/test_search_cache.py` 及 `src/test_paired_wire.py`。A 机用 `python -B src/paired_run.py issue` 签发授权并同步两机。等待已有候选结束后用 `python -B src/paired_run.py` 接续训练，恢复时追加 `--resume --stop-after A1-R`。只有两处接收端分别核验并返回回执后才释放临时文件，断连时保留本轮文件。

## 第二十四轮整步曲线对照

计算与测试只在已核实身份的两台授权服务器上执行，Mac 只承担编辑、远程调度监控及备份核验。复用第 56 段人体、固定 v1.4、训练起点及原始评估器，正式起点和独立真人封存。先核对授权期限和原始文件摘要。

用 `src/stride_coverage.py` 核查训练样本对整步曲线的覆盖。对已保留的训练记录，用 `src/heel_clock.py` 和 `src/clock_response.py` 检查按历史触地估计步相的影响。用 `src/test_clock.py` 检查因果性，评估器触地规则保持不变。用 `src/test_curve.py` 检查 15 段的膝角和垂直力变化表示，以及共同误差和起点间差异的分解。

核验前一轮签发记录，双机在原始训练目录用 `python -B src/test_curve_wire.py` 验证调用关系。A 用 `python -B src/curve_run.py issue` 签发并同步到双机。当前候选结束后由 `python -B src/curve_run.py` 接手，必要时附加 `--resume --stop-after A1-R`。已有票据不可重新签发。训练搜索对照 14 个合法起点，再用独立的 18 个训练起点复核。每份策略完成等预算的人体 PPO 和全部 24 个开发起点评估。部署和回放均不启用搜索教师。
