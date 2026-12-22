# Myo-NMI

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
