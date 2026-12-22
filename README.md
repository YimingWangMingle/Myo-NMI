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
