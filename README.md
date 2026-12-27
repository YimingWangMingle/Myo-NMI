# Myo-NMI

[H1 passive Human PPO development results](experiments/H1/RESULTS.md) · [Reproduction instructions](REPRODUCE.md)

Simulation-only reconstruction of the M4r-V2 moving-start pilot. This repository
contains new source code. The original M2 generator, training checkpoints,
initial-state library and reward implementation were unavailable. The private
M4r Lite input kit is a runtime dependency and is intentionally excluded.

## Physical interface

Use a Linux host, Python 3.12, a C++17 compiler and the private kit. Set
`M4R_LITE` to its absolute directory. Use a separate environment for official
SMAT checks. Place experiment outputs outside this checkout.

```bash
python -m venv ../env
source ../env/bin/activate
pip install -r "$M4R_LITE/physics-requirements.txt" numpy==2.2.6 pillow==12.0.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd "$M4R_LITE" && python tools/quickcheck.py)
bash build.sh
python test_contract.py
mkdir -p ../diagnostics
(cd ../diagnostics && python "$OLDPWD/probe.py")
```

The kit supplies the verified Stage 2 actor, SMAT model and reference,
assist-sim Hippo assembly, strap equality discovery, capacity schedule and
force scaling. SMAT-Exo is pinned at
[b147cf20](https://github.com/Fitz-Yuan/SMAT-Exo/tree/b147cf20c1e3541a7786a5aa0304e125c213575e).
The reconstructed assembly retains collisions and the reference human hip
ranges. Its two motors act on the device hinges. One 50 Hz control interval
contains 24 MuJoCo steps at 1200 Hz. A pelvis height below 0.70 m ends a run.
Strap offsets above 50 mm disqualify a demonstration. Motor protection uses
a one-second ramp, a 4 Nm absolute limit, a 32 Nm/s slew limit, and suppression
of outward demand within 0.04 rad of either device hinge limit. Soft-limit
excursions are reported separately. This is a simulation protocol and does
not establish human safety or clinical benefit.

## Stage 2 compatibility

Use the kit source verifier to obtain the pinned SMAT checkout. In a separate
Python 3.11 environment install the upstream repository and its pinned
requirements. From its `rl_train` directory, run `check_smat.py` by absolute
path, passing a dedicated copy of the upstream `stage2_exo_mass` directory.
Use EGL on headless NVIDIA hosts. The check compares action means against
native deterministic inference and replays each physical interval from the
corresponding native integration state.

The official class inherits from `env_base.MujocoEnv`. Its robot maps normalized
muscle actions linearly to the actuator range. Apply `(clip(a, -1, 1) + 1) / 2`
exactly once. This supersedes the sigmoid used by the kit's historical
diagnostic. The native locked-start comparison over 189 intervals measured
maximum actor error below 1e-6 and excitation error below 3e-8.
The original passive model and the reconstructed Hippo have different masses.
Normalize foot sensors by each compiled model's total weight.

## PPO checkpoints and starts

Use CPU PyTorch 2.9.0, Python 3.12, NumPy 2.2.6 and MuJoCo 3.4.0.
Use one thread per worker. Run outside the checkout in a private directory.
Set `SRC` to the absolute path of this checkout, retain the environment
variables from the physical checks and install the CPU build of PyTorch.

```bash
python "$SRC/train.py" human human --steps 4096 --validate 6
python "$SRC/screen.py" human/00004096.npz --seconds 20
```

The pilot froze the first 4,096-transition update of the Stage 2 wearer.
The longer run reached 253,952 transitions. Selection used development
episodes only. The internal human speed feature was held at 1.25 m/s. The
speed reward and evaluation target are 0.90 m/s. No pose, velocity or
activation is overwritten during walking.

Eight processes collect 512 transitions each per update with seed 5601.
Fixed Gaussian exploration uses half the official standard deviations
for the wearer and 0.25 for the device. PPO uses clipping 0.2, GAE 0.95,
discount 0.99, gradient norm 0.5 and a KL stopping threshold of 0.015. Actor
learning rates are 1.5e-5 and 3e-5 respectively. The critic rate is 5e-4.
The 30 s training horizon and falls end a return. Both nominal device
outputs have zero initial means. Nominal inputs are device angles R/L in
radians and angular velocities R/L divided by 6 rad/s. Context appends
(capacity − 1)/0.3 in L/R order. Added actor and critic columns start at zero.

The replacement per-step reward is 0.02 times the following sum with an
additional −0.5 for falls. These coefficients are reconstruction choices.

* 1 for survival plus joint tracking with the SMAT configuration weights,
  using exp(−8 error²) on positions and velocities. The reference advances
  by 0.90/1.28 frames per interval with velocity targets scaled to 0.90 m/s.
* Add exp(−5 (vx − 0.90)²) weighted by 2.5 during early human adaptation
  and 5 for the device or after 500,000 human transitions.
* Subtract 0.01 times the temporal mean of the sum of 26 squared muscle
  activations, 0.002 times squared torque norm in Nm², and 0.02 times squared
  command change in Nm².
* Subtract 0.25 times squared excess of peak strap separation above 40 mm
  in units of 10 mm, capped at 9 before weighting.

The passive training pool uses up to 20 past walking states per worker and
a 30% moving reset probability once populated. The later stride banks retain
integration states, source ticks, histories, phases and contiguous states
between consecutive right-foot strikes. Foot contact requires the combined
foot and toe signal to exceed 20 N. The split uses disjoint source frame
ranges. Test sources share the underlying reference recording.

Each numbered .pt checkpoint saves the PPO networks, optimizers and parent
random-generator states. The matching .npz contains the inference actor.
Use `--resume <checkpoint.pt>` with the original configuration and a larger
step budget. Workers begin new episodes on resume. Exact continuation of the
training stream is not guaranteed.

## Pilot and replay

Use FFmpeg and FFprobe with H.264 support, DejaVu Sans, Pillow, EGL and
a working GPU driver. The training process does not render. Launch the
following from a private experiment directory in a tmux session with
the active environment. Save all console output to private logs.

```bash
bash "$SRC/pilot.sh" human/00004096.npz pilot >pilot.log 2>&1
cd pilot
python "$SRC/starts_bank.py" human.npz heldout heldout.npz --count 30 --sources 224 --workers 7
python "$SRC/heldout.py" human.npz context/00053248.npz heldout.npz validation --workers 7
```

The pilot builds training and development banks, then trains nominal PPO
and expands it to Context PPO. A 50,000-step budget per device stage rounds
up to 53,248 transitions in whole batches. Use the numbered checkpoint,
not an automatically changing symlink, when comparing a recorded run.
The Context stage mixes two parts dynamic 30 s scripts with one part
constant normal and one part constant reduced capacity. The 90 s acceptance
schedule uses knots at 0, 20, 50, 60 and 90 seconds. Left and right glutmax
and hamstrings reach 0.98 and 0.95 of their nominal active force, then recover
to 0.993 and 0.9825. The last sampled interval starts at 89.98 seconds.

The development screen advances each start through 5, 30 and 90 seconds.
The short screening gate uses the 30 s schedule. The lowest-index start
passing every gate supplies the video. Failed runs remain on disk.
The mean forward velocity window is 0.81 to 0.99 m/s. The 90 s video samples
every other control boundary at 25 fps. A contiguous excerpt covers seconds
35 through 65. The renderer matches the display plane to the width of the
heightfield and shows lateral displacement. It uses stored states, with
no extrapolation. Video checks cover duration, timestamps, decoding and
frame-by-frame identity of the excerpt.

For an existing private delivery directory with models, starts and evaluation
subdirectories, the following commands verify the saved run and create a
new evaluation in a fresh directory. The checks use the same binary builds
as training. Numerical drift across other builds can change long trajectories.

```bash
python "$SRC/verify.py" "$DELIVERY"
python "$SRC/evaluate.py" "$DELIVERY/models/human.npz" "$DELIVERY/models/context.npz" \
    "$DELIVERY/starts/dev.npz" replay --index 1 --seconds 90
python "$M4R_LITE/tools/pilot.py" --check replay/rollout.csv --mode correct --seconds 90
python "$SRC/video.py" replay
```

The trace contains 4,501 integration states and 108,000 physics records.
Each physics row contains start time, ending height, left-boundary gaps
R/L, measured torques R/L, ending slider positions and device angles R/L,
actuator velocities and work R/L, sum of squared activations, contact count
and 26 muscle forces. The interval maxima include the final boundary.
Positive and negative motor work use measured actuator forces and velocities.
The activation cost sums all 26 squared activations before integration.
Its scale is not directly comparable to the lost historical metric.
