# H1 · 正常肌力、被动 Hippo 的连续 Human PPO

本分支从 C2 的 `b34df7db08b860d4ce2f53695600ceaf2d00095d` 派生。只训练人体的 26 路控制。保留人体内部条件 1.25，验收目标为 0.90 m/s。预训练来源、仿真资源、起步库和录像均保存在授权私有工作区。以下为开发集实验，未开启独立正式评估。

## 数据和入口

分别在两台 Linux CPU 机器建立独立的 H1 工作目录，下面的命令都从该目录运行。将此分支代码置于 `src/`。复用已验证的 C2 环境，令 `C1_BASE_ENV` 指向已有仿真环境脚本，提供解释器、M4R_LITE 和 DELIVERY。依赖和物理资产准备见 [C2_REPRODUCE.md](C2_REPRODUCE.md)。此外需要 tmux、flock、rsync、FFmpeg、ffprobe、OSMesa 和 Pillow。预置文件如下。

- `seed/human.pt`、`seed/human.npz`、`seed/physics.json` 来自相同 C1 种子与 C2 物理指纹。
- `results/starts/train.npz`、`train.json`、`wide.npz` 来自原始 C2 起步库。训练只使用 96 个训练来源。原有 dev 仅用于冒烟。无需复制封存测试集。
- `H=A` 使用 67 维输入。B 机设 `H=B`，使用 69 维输入。两线起始动作与 66 维 C1 等价。B 增加世界坐标过去 1 秒的行进方向及历史有效位。历史不足时两列均为 0。

```bash
umask 077
export H=A
source src/h1env.sh
python -u src/h1prep.py >logs/baseline.log 2>&1
python -u src/h1smoke.py >logs/smoke.log 2>&1
python -u src/h1media.py preview </dev/null >logs/preview.log 2>&1
python -u src/test_h1.py >logs/preflight.log 2>&1
python -u src/test_h1ops.py
bash src/h1.sh start
bash src/h1.sh status
```

预检确认双方 inputs.json 文件哈希一致，C1 在原始 wide 上严格通过 11/24、跌倒 13 次、严重违规 0。冒烟用独立进程池分别做 6 和 8 worker 的 4096 步更新、保存、中断、恢复和再更新。验证网络、Adam 计数、模拟器状态、推理导出和评估隔离。两机均选中 8×512，训练进程及线性代数库限制单线程。训练不渲染。预览仅抽取原始状态。单元测试中的模拟门槛数据不进入结果。

## 连续过程和人工控制

每次采集 4096 个新控制步，batch 为 512。初始学习率 5e-6，探索倍率 0.15，位置、侧向、方向和速度项权重为 1.2、25、1.2、2.5。时域为 8/25/90 秒，90 秒占 80%。两个进程分别保留模型、优化器、随机流、相位采样和物理状态。每 16384 步落盘，每 65536 步评估全部 24 例。继承 151552 步单列。首次比较节点为每线 524288 新步，无隐式停机期限。H1 读取检查点内的 inherited、added、updates 等字段记录进度。共享历史配置中的 base_step、budget 和 switch 仅为兼容字段，不控制 H1 的计步、终止或速度奖励。

若走满但速度不合格，先诊断内部速度条件、起步库同侧触地间隔与实际相位差。速度项的初次独立调整只增加权重。后续停滞时可只改 pace_mix，在同一 0.90 目标与同一总权重下，用最近 50 个控制间隔的骨盆位移计算平均速度并混合原瞬时速度得分。首秒没有完整历史时保留原值。该改动只发生在训练奖励，验收仍按完整回合的真实位移和用时计算。

```bash
bash src/h1.sh pause
bash src/h1.sh resume
bash src/h1.sh status
bash src/h1.sh archive
```

人工停止用 `bash src/h1.sh stop`。停止后仅按明确指示恢复。已确认的结果阻止后续启动。授权机器使用 `bash src/h1.sh reboot-hook` 安装仅针对该任务的重启恢复，使用 `bash src/h1.sh disarm` 移除。相同异常连续发生两次会保留日志并等待诊断。先修复再 resume。每次恢复核对哈希及 worker 数量。不要从不可信来源加载含 worker 状态的训练文件。

- `results/current.json` 负责续训，`best_wide.json` 按原 C2 顺序选模，`last_safe.json` 记录经过评估且无严重违规的恢复点。正常退步仍从当前策略续训。
- `status.json`、`progress.jsonl`、`wide_episodes.csv`、`changes.jsonl`、`rounds/*/paired.csv` 分别记录当前阶段、历次评估、逐起点结果、调参依据和配对变化。可用 `python src/h1diagnose.py rounds/000000065536` 核对方向、分侧响应、跨步速度和绑带峰值时刻。
- 判定哪条线保持对照时，按最近四次完整评估各自的最佳排序比较。若某线的历史最佳仍高、当前多次出现严重违规，依然按当前窗口比较。全程最佳和验收标准保持不变。同一配置连续两个窗口共八份模型都因严重违规被隔离时，同时保留原始表现趋势与严重违规总数。若违规不降且无新的合格最佳，触发下一项单因素试验。停滞时只调整一项，针对持续间隙违规优先调整训练中的间隙惩罚，保留完整起点、原始接触与限位。
- 若间隙惩罚未能改善起步阶段的瞬时峰值，可独立试验 gap_onset。训练前 100 个控制步内，每次创下新的绑带峰值才扣除对应的增量代价。首帧仅作为基准。验收仍计入首帧和全程所有峰值。可单独提高 8 秒和 25 秒训练回合比重，保留 90 秒回合。若仍有起步问题，单独试验 startup_weight，将原始前两秒的 PPO 样本按权重计入 Actor 损失，并归一化总权重。每条数据仍来自当前策略，训练起点始终来自原始训练库。若启动阶段持续失稳，可单独试验 startup_mix，以最近至多 512 个已结束的原始训练回合估计前 20 秒跌倒与前 2 秒绑带峰值的风险。按支撑侧和相位平滑，在 96 个训练来源内重采样并保留均匀分量。恢复回合、旧版缺失相应字段的回合及开发评估均不进入这个统计。
- 仅真值 24 例全部完成评估后计算门槛。每例一次初始化，4500 个 50 Hz 控制步，物理频率 1200 Hz，连续 90 秒，无跌倒，骨盆高度至少 0.70 m，均速 0.81–0.99 m/s，至少 4 次交替触地，绝对终点侧移至多 1 m，绑带峰值至多 50 mm，满足原限位及执行约束。另核对逐物理步两电机实际力矩为零、肌力恒定和数值有限性。严重违规沿用 `p0r_conf.hard`。跌倒案例的绑带超限仍单独记录。

## 中继和复核

Mac 工作目录下使用 `src/` 和受限的 `ops/`。在仅本人可读的 `ops/connections.json` 中将 A 和 B 映射到现有 SSH 命令参数数组，最后一项为主机别名。复用已认证连接，启用严格主机密钥校验和批处理模式。固定使用各 SSH 用户主目录下的 h1 子目录。中继与备份分别在持久会话中运行。

```bash
python3 -B -u src/h1bridge.py relay
python3 -B -u src/h1archive.py batches
```

中继同步状态并由 A 汇总。离线时两个调度器仍能独立训练、选模及冻结候选。严格通过至少 22/24 且严重违规为 0 时，源机冻结权重，中继向对机传输推理文件与来源摘要，校验后触发 `bash src/h1.sh verify`。对机在安全边界保存后重新加载，独立跑完相同 24 个来源，核对起点、步数、逐例结果和关键浮点指标。仅复核一致且同样过门槛才广播停止。差异留档排查。复核使用同一开发集。

在协调端运行 `python3 -B -u src/h1finish.py watch`，复核成立后才会启动选模、图表、渲染和双机归档。也可在确认后直接运行 `python3 -B -u src/h1finish.py`。脚本先将复核机的最终记录同步至入选机的 `results/other/`。入选后从对应评估目录准备 `results/selected/`，执行 `bash src/h1.sh render` 生成会议素材，`bash src/h1.sh archive` 生成私有快照。Mac 上运行 `python3 -B -u src/h1archive.py final A B` 完整校验两机 SHA256SUMS。热备仅对已复制且元数据未变化的文件使用校验缓存。录像不使用补走或循环。如需复核控制时刻的完整数据，在两机选模完成后分别运行下列命令。先在复核机生成摘要，再在入选机提供该摘要的 SHA-256。两次计算都只读取原轨迹。激活和肌力按各控制区间的末物理步对齐。该额外核验与原始 C2 门槛分开记录。

    python src/h1audit.py cache/control-audit.json
    python src/h1audit.py cache/control-audit.json --peer-sha256 "$PEER_SHA256"

入选机可用以下命令从已选定的轨迹生成或复用全部四段录像并打包。俯视画面的参考线由世界坐标生成，未修改仿真模型。短失败案例在最后的真实状态定格 3 秒，屏幕保留实际终止时间。

    python src/h1delivery.py report
    bash src/h1.sh render
    python src/h1delivery.py meeting
    bash src/h1.sh archive

以下为原有 P0 说明，与上面的 H1 流程相互独立。

---

# P0 CPU stability and load evaluation

P0 extends the reconstructed moving-start baseline at commit
`f1c2c36c62f0c5f22b8fa2b50ba0de6c6c40beb0`. It uses external private
inputs. The repository contains no checkpoints, datasets or recorded trials.
Use Linux x86-64, Python 3.12, g++ with C++17, CPU PyTorch 2.9.0, NumPy
2.2.6, MuJoCo 3.4.0, Pillow 12.0.0, matplotlib 3.10.7, PyOpenGL 3.1.10,
libosmesa6, ffmpeg with libx264, ffprobe and DejaVu Sans.

## Layout and original check

Use an independent environment on each worker host. Set `ROOT` to a new
private experiment directory, `H` to A or B, `M4R_LITE` to the private
kit, and `DELIVERY` to the reconstructed baseline delivery. Use absolute
paths. Clone the feature branch into `$ROOT/src` and keep the baseline in
a separate worktree. Retain per-job logs by running each long command
inside its own tmux session with stdout and stderr redirected to a file.

```bash
set -euo pipefail
umask 077
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export RUN="$ROOT/jobs/$H" SRC="$ROOT/src"
mkdir -p "$RUN/pre"
cd "$ROOT"
git -C src worktree add --detach "$ROOT/base" f1c2c36c62f0c5f22b8fa2b50ba0de6c6c40beb0
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0+cpu
pip install -r "$M4R_LITE/physics-requirements.txt" numpy==2.2.6 pillow==12.0.0 matplotlib==3.10.7 PyOpenGL==3.1.10
(cd "$DELIVERY" && sha256sum -c SHA256SUMS)
test -z "$(find "$DELIVERY" -type l -print -quit)"
(cd base && bash build.sh && python test_contract.py)
cp -a "$DELIVERY" "$RUN/pre/reference_copy"
python base/verify.py "$RUN/pre/reference_copy"
python base/evaluate.py "$DELIVERY/models/human.npz" "$DELIVERY/models/context.npz" \
    "$DELIVERY/starts/dev.npz" "$RUN/pre/replay" --index 1 --seconds 90
python "$M4R_LITE/tools/pilot.py" --check "$RUN/pre/replay/rollout.csv" --mode correct --seconds 90
(cd src && bash build.sh && python test_contract.py && python test_p0.py && python test_report.py)
python src/p0.py baseline
python src/derive.py "$RUN/baseline"
```

A handles the bare and passive conditions plus a separate 0.90 m/s
human-feature check. B handles nominal and context control, and the
paired ±0.5 Nm load probe in `test_p0.py`. Use the signed world-frame
connect reaction on the human-side body. Its point-Jacobian projection
is cross-checked with the constraint Jacobian transpose. Other constraint
terms can counteract the projected moment, so it is not net assistance.

## Training schedule

All training here starts from existing checkpoints. The active environment
uses normal capacity throughout. The 65th human feature remains 1.25 m/s
for model selection, and task speed is always 0.90 m/s. The reference
Human checkpoint was at 4,096 transitions. Device checkpoints were at
53,248. Each successful block retains optimizer and parent RNG states.
A resumed worker starts a new episode. Do not expect bitwise continuation
of an interrupted sampling stream.

```bash
# A, original objective
bash src/fit.sh human human1 "$DELIVERY/models" 0 .01 1.25 49152
# B, lateral penalty
bash src/fit.sh human human1 "$DELIVERY/models" 20 .01
```

A consumed 16,384 additional transitions in an interrupted first attempt.
The evaluation cache was uninitialized before the first checkpoint was
finalized. The fix is included here. The successful rerun used the
remaining 49,152 transitions of that block starting from the original
checkpoint. Match the first three updates of 16,384 transitions across
the two branches when comparing equal budgets.

For round two copy A's `human1/00053248.{pt,npz}` to
`$RUN/seed2/human.{pt,npz}` on both hosts. Verify both hashes. The
lateral term subtracts 0.02 × min(2, c × v²) per control interval, using
an exponential average of world lateral velocity with update weight 0.04.
The second comparison changes the training start distribution. With
`--moving-bank`, 70% of starts use the train-only stride bank and the
remainder use the original reset procedure.

```bash
# A
bash src/fit.sh human human2 "$RUN/seed2" 80 .01
# B
bash src/fit.sh human human2 "$RUN/seed2" 80 .01 1.25 65536 --moving-bank
```

On the aggregation host collect the two `jobs/{A,B}/human{1,2}` trees,
including numbered checkpoints, development metrics and completion
markers. Never share write access between the jobs. Transfer closed
files through the coordinator. Work from `ROOT` in each command.

```bash
python src/choose.py human jobs
# Copy jobs/models to both hosts. Verify identical files.
bash src/phase3.sh "$ROOT/jobs/models"
bash src/device2.sh "$ROOT/jobs/models"
```

The device objective increases the coefficient of the measured sum of
activation squares from 0.01 to 0.10. Torque and command-change costs
stay unchanged. There is no reward for increasing torque. Each block
adds 65,536 transitions in 8 × 512 batches with a minibatch of 512 and
screening every additional 16,384 transitions. The two device stages
have distinct histories. Their difference cannot isolate a context effect.

## Lock and one-shot holdout

Collect `active`, `nominal1`, `nominal2`, `context1` and `context2`
under their respective host directories. Select using only the six
development starts. A candidate with any hard protection or strap
violation ranks behind a clean candidate. Rank passes with the lateral
gate first. Break ties by original gate passes, completions, mean absolute
lateral displacement and speed error among completions, then exploratory
paired cost. The lock binds source inputs, checkpoints, split and limits.

```bash
python src/choose.py device jobs
sha256sum jobs/models/lock.json
# Copy the complete locked models folder to each host, verify hashes,
# then set LOCK_SHA to the same confirmed digest on both hosts.
python src/show.py "$ROOT/jobs/models"
python src/derive.py "$RUN/show"
bash src/blind.sh "$ROOT/jobs/models" "$LOCK_SHA"
```

Use exactly one run per held-out cell, A for 0–14 and B for 15–29.
A started marker without a completed result requires diagnosis. Do not
remove the marker to re-run a bad outcome. Completed cells are cached.
No Exo transfers body state by name to the original 83.50026 kg human,
recomputes contacts, and uses its own total weight. The 88.40226 kg
wearer keeps all hardware and constraints. World lateral position is
pelvis world Y. Heading uses the horizontal projection of the pelvis
local X axis. Displacement relative to this initial heading is reported
separately. The 1 m net displacement gate augments the original gates.

## Statistics and playback

Collect each job's summaries, compact traces, transfer probe, training
JSONL and numbered checkpoints. Run the analysis on A. Copy the chosen
development trajectories to B as real files. The entries in
`jobs/plan.json` map paths under the movie directory to source folders
under `jobs`. For each entry provide its original `metrics.json` and
`trace.npz`, and copy `plan.json` into the movie directory.

```bash
python src/report.py jobs
python src/mechanics.py jobs
python src/plan_video.py jobs
python src/p0video.py movies
```

Report a separate normal-strength table and a scripted Context regression.
The per-distance cost uses the temporal integral of the sum of squared
activations of all 26 muscles, divided by positive forward distance.
No conversion to metabolic energy is implied. Primary comparisons require
both P0 passes and a speed difference no larger than 0.03 m/s. Use 10,000
paired bootstrap resamples of the distinct sources with seed 5601. Report
coverage, common completions and common first-five-second windows even
when there are no eligible pairs. A positive effect requires at least ten
eligible pairs, a positive lower confidence bound and no stability or
speed sacrifice. No holdout outcome is used for video selection.

## P0-R guarded continuation

The path-tracking entry points use the original P0 code at
`abc935d1b043b565c554a6f532b4e0761e1e4767`. Keep both the P0 run and
its input kit read-only. Set the environment as above. Keep PREBASE at the
P0 experiment root, PREV at its per-host job directory, DELIVERY at the
restored input bundle, and M4R_LITE at the original kit. ROOT is a new
private workspace, SRC its source checkout, RUN a per-run private directory
with the same basename on both machines. Run the following from ROOT.
The root, input and job paths must agree on the two machines. Export H as
A or B and include SRC on PYTHONPATH. Preserve the numerical library thread
limits above. Limit LP_NUM_THREADS to 1. Only A needs Optuna 4.6.0.
Build interval.so with the existing build script before running the checks.
No clouds, accounts, credentials or host connections are provisioned by
these scripts.

### Guard and handoff

The original authorization ends at 2026-12-27 00:00 UTC. The compiled
cutoff is deliberate. Expired or closed runs cannot be resumed by changing
the host timezone, restarting a queue or deleting a log. A future run
requires separate authorization, a newly reviewed absolute cutoff, new
private directory and new control file. The self-test uses a separate
temporary directory and a simulated deadline. It terminates only its own
process group.

Prepare the same private control JSON on both machines. It includes
`run_id` equal to the run directory basename, `deadline` as Unix time,
`spent` in CNY, `primary` set to nominal, and two records under `hosts`.
Each record specifies `hour` in incremental CNY per hour, `from` as the
absolute start of billing and `unit` in seconds. The original machines
were prepaid and had zero marginal cost. The more restrictive of time
and spend wins. Do not reuse the original cost assumptions on paid
instances. A stopped process does not release a cloud instance.

```bash
umask 077
python src/p0r_auto.py selftest
python src/p0r_auto.py preflight "$CONTROL"
tmux new-session -d -s p0r 'python src/p0r_auto.py start >guard.log 2>&1'
python src/p0r_auto.py status
```

Each host needs its own environment exported inside tmux. Use the same
control file digest. Keep a single coordinator on A. A private relay
copies closed files from each host's outbox to its peer's inbox, using
atomic renames. It never shares the live SQLite database. Preserve file
names and verify referenced weight hashes. Mirror the two job trees
separately for backup. A remote guard is independent of this relay.
Use `python src/p0r_auto.py pause` on each host for a manual stop.
`python src/p0r_auto.py summary` reads the terminal report.

### Versioned stages

Submit stage descriptors once, in order, after confirming their prerequisites.
Each descriptor names one local allowlisted script and its SHA-256 digest.
The two hosts execute the same stage list. Wait for each .done record and
check its return code. Use a fresh descriptor name only after diagnosing a
failed stage. Earlier valid checkpoints stay in their original directories.

```python
from p0r_auto import BASE, root, dump, sha, allow
def submit(order, script, last=False):
    f = root() / "stages" / (order + ".json")
    assert allow(new=True) and not f.exists()
    dump(f, dict(script=script, sha=sha(BASE/script), args=[], finish=last))
# Submit only when the guard is ready and the previous stage has succeeded.
# submit("01-bank", "p0r_prepare.py")
# submit("02-diagnostics", "p0r_diag.py")
# submit("03-regression", "test_p0r.py")
# submit("04-paired", "p0r_smoke.py")
# submit("05-search", "p0r_study.py", True)
```

Between the first two stages exchange the wide and blind bank files,
rules and digests under RUN/starts. The screened six and the 24-source
development set stay distinct. The 30-source blind set excludes the
original bank and the first 128 original generation attempts. Each of
six phase bins has equal representation. The only eligibility tests
use physical stride boundaries before any new candidate is run. The
source IDs identify reference episodes, not independent people.

The diagnostic stage uses development traces and the already recorded
P0 historical regression. Each axis is checked against the pelvis
world position. Heading estimated from multiple foot strikes is a
diagnostic only. For P0-R the original 65 features may be followed by
tanh of signed world Y departure in metres, then optionally tanh of
four times the filtered lateral velocity. Only a physical reset updates
the target line. New input columns in actor and critic start at zero.
A warm start resets both optimizers. A recovery from the same trial
loads both optimizers and checks the real learning rates. The first
16,384-transition interval is also the recovery test. The worker starts
from a new episode after process restart. Within a process a 512-step
rollout boundary never resets the environment. Time-limit bootstrapping
uses the last observation before reset and cuts the GAE recursion there.

A trial descriptor records its start hashes, step origin, cumulative cap,
seed, horizon, cost weights and model width. The training command is
generated by `p0r_conf.py`. It is saved next to the trial configuration.
`fit.sh --trial` consumes the configuration. For a late-exposure study
the recorded launch uses `p0r_late.py` or `p0r_support.py`, preserving
the initial policy while changing the exploration standard deviation
or the training bank. The additional support bank uses only unused
training-range sources and explicit phase/contact strata. No evaluation
source is copied into training. The present run introduced adaptive
cohorts from cohort 4, exposure control from 9 and additional training
support from 12. Use the archived book, per-trial arguments, source
digests and optimizer checkpoints to replay exact tickets. TPE sampling
order itself can change with asynchronous completion order.

### Decision and archival

The six-start screens store a control-rate trajectory plus substep
effort and safety summaries and retain failure tails. The selected
video replay and any one-shot blind validation include raw substeps.
Use `reports`, `book`, `trials`, `eval`, the A database snapshot,
`historical` and `movies` as separate private outputs. Recompute
SHA-256 after transfer. The eligible primary device is Nominal. Only a
Passive wide-development pass rate of at least 90% without hardware
faults can unlock device training. A single blind lock controls both
hosts, and only the original five conditions at each source can enter
the final test. All earlier P0 criteria remain in force. A 90-second
development movie cannot substitute for the independent stability or
paired unloading tests. A closed blind set has no measured pass rate.
