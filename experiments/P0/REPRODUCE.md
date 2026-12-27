# P0 CPU stability and load evaluation

P0 extends the reconstructed moving-start baseline at commit
`f1c2c36c62f0c5f22b8fa2b50ba0de6c6c40beb0`. It uses external private
inputs. Project checkpoints are available in the release. Raw datasets and recordings remain private.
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
