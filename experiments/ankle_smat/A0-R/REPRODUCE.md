# A0-R 复核与复现

范围仅为 v1.1 与 v1.4 的仿真迁移和传力验收。当前批次已封存。复查结果无需重跑仿真。复现必须使用新的私有工作目录和独立队列。不要移除原批次或旧训练的停止标志。

## 在已有 Mac 归档中复查

在本轮目录中执行下列命令。第一条只读，第二条校验本地备份，第三条查看各组分母。

```sh
./run --status
shasum -a 256 -c SHA256SUMS
cat evaluation/groups.csv
```

用 `unzip -t Meeting.zip` 检查会议包。完整回放对应同一个起点的连续物理步。每 40 个物理步抽一帧，与 50 Hz 控制轨迹独立保存。影片的起点、起止时间、姿态哈希、人体 XML、设备配置和模型权重记录在 `videos/manifest.json`。片中速度取过去最多一秒，初始时刻读取瞬时速度。踝矩是装置对人体的力矩。

## 私有输入

- 本次代码以项目提交 `74a8d27dac1d58dcb4528171342154b6308f92fc` 的 ankle-1.1 评估器为基础。仿真依赖 Python 3.12、NumPy 2.2.6、MuJoCo 3.4.0。只读核验原检查点用 CPU 版 PyTorch 2.9.0。图表使用 Matplotlib，渲染使用 OSMesa、Pillow、Noto Sans CJK 和带 libx264 的 FFmpeg。Mac 解码可用 imageio-ffmpeg。
- 需要项目所有者授权的旧版运行目录、两个原始开发包、26 肌模型、锁定的开发库、七人参考、已验证的 056 检查点及原始 A0 被动 02 和 A1 无设备 18 轨迹。检查点共 12,210,176 步，扣除 H1 的 8,146,944 步后实际继承新增 4,063,232 步。本轮不更新权重。两个接入包均按原字节导入，修改仅涉及宿主目录寻址。
- 只允许从 `reference/starts/dev.npz` 读本批 24 个开发起点，散列为 `036f02318958f3ffd88db1a002be37659ea04a40bbc0b28c8c7fd77dd8ee5467`。开发编号从 00 开始。推理完全确定性，固定输入、起点、种子规则、频率、阈值先锁定。正式起点和独立真人数据不参与。
- 不将开发包、模型、原始运动、真人数据、密钥和服务器寻址写入公开仓库。公开代码位于 `ankle_smat/a0r`。私有输入不会随 Git 分发。

## 从头复现的顺序

1. 以新运行标识建立独立目录，保留 `src/`、`ops/`、`run` 和 `protocol.yaml` 结构。将原先的训练器暂停并核实可恢复检查点。主机的授权连接配置和租期从旧项目私有运维目录读取。确认两个服务器的旧调度器均有 STOP 文件。先在两台机器建立同名的空工作目录。仅向授权机器发送所需文件。
2. 令 BASE、OLD、NEW 分别指向原运行器和两个只读包。准备、锁定、短测、交叉核验、按起点运行的命令如下。每台主机需要独立角色 A 或 B。单入口在已有通过短测的工作区支持断点重启。

```sh
python -B src/prepare.py "$BASE" "$OLD" "$NEW"
python -B src/run.py --freeze
python -B src/base.py 11
python -B src/base.py 14
python -B ops/relay.py send AB inputs reference runtime src lock.json plan.json protocol.yaml
python -B ops/relay.py sh AB 'mkdir -p logs work && python -B src/run.py --short'
./run --resume --stop-after A0-R
```

3. Mac 协调器核对两个包的自检、真实导入路径、固定输入动作、短时接触及载荷。任意不一致即中止批量启动。Linux 工作者只认 `plan.json` 的任务，按协议散列、版本、条件、起点和主机互斥标记运行。服务器内部独立入口为 `python -B src/run.py --resume --stop-after A0-R`。中断时先校验已完成的输出与移交回执，已跌倒回合不会重跑。整组迁移需先获得原主机的回执。不得改写协议继续旧任务。
4. 两台机器在空余核心运行 `python -B src/archive_check.py`，逐文件核对状态、动作、接触、力矩及归档。Mac 在主任务结束后运行 `python -B ops/reels.py`，将选中轨迹的渲染快照分发至双机。回收两机 logs、out、video_jobs、legacy 中的对应数据，保留原始树和每机核验清单。若从新标识重做，旧任务暂停证据应另存至对应的 `legacy/A`、`legacy/B` 目录。归档复算命令如下。

```sh
python -B src/analyze.py R2 R3 R4
python -B src/energy_check.py
for v in 11 14
do
  python -B src/base.py "$v" post
  python -B src/platform_probe.py "$v"
  for path in A0 A56
  do
    python -B src/late.py "$v" "$path"
  done
done
python -B src/study.py
python -B src/figures.py chain statics dynamic walking
python -B src/assemble.py
python -B src/verification.py --archives --gates
```

5. 将版本对照表放在本轮根目录，核对所有证据路径。对两机分别执行 `python -B src/run.py --stop --stop-after A0-R`，取回状态。只在完成本地全量解码、片段抽看、ZIP 解压、哈希复查和 Git 引用核验后单独签署 G7。归档脚本不会替用户授权发布，也不进入下一阶段。

## 数据口径

`trajectories/` 是按任务和主机分类的硬链接视图，指向同一份本地归档，不重复计数。各回合 NPZ 中的 time、qpos、qvel、act、obs、action、hit 和 command_N 是 50 Hz 记录，最后一帧的动作栏为空占位。physics 为逐物理步数据，columns 给出字段和单位。完整回合的物理明细按 float32 归档，控制帧、渲染帧和失败轨迹保留原精度。硬约束和统计均在压缩前按双精度计算。无传力时只保留关节角和人体力矩。早跌按最后真实物理步终止。

静态试验每个角度的扫角序列、40 N 阶跃和 100 N 阶跃分别清状态，序列内连续推进。动态试验只回放已记录的踝运动，在小腿随动坐标系中按原几何恢复两端位置。踝关节与足跟间没有额外活动关节。A0 直接核对逐步归档端距。只在离线重放中使用事后周期，闭环 08 的时序只取已经发生的触地。界面耗散、有效弹性势能、位置边界功和有限步长误差分别列在 energy、passive_cycles 与 convergence 表中。

## 公开范围

公开版将安装几何的四个常数改为从授权配置读取。独立几何计算不调用开发包的传力函数，原版及公开读取方式在两条完整踝角轨迹上的端距、力臂逐项核对相等。导入方式的变化会产生新的代码锁，原实验散列仍保留在私有归档。公开库不包含原始几何表、轨迹、模型、服务器连接信息或会议视频。
