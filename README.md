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
