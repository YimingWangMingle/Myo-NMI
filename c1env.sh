# Source from an isolated C1 workspace. Inherit only the simulation environment.
export C1_HOME="$PWD"
: "${H:?choose A or B}"
export C1_HOST="$H"
: "${C1_BASE_ENV:=$HOME/p0cpu/env}"
source "$C1_BASE_ENV"
cd "$C1_HOME"
export H="$C1_HOST" SRC="$PWD/src" RUN="$PWD/results" ROOT="$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unset P0R_ACTIVE P0R_CONFIG P0R_EVAL_ID
export C1_CPUS=$(python -c 'import os, pathlib as p; f=p.Path("/sys/fs/cgroup/cpu.max"); a=f.read_text().split() if f.exists() else ["max"]; print(min(8,len(os.sched_getaffinity(0)),int(a[0])//int(a[1]) if a[0]!="max" else 8))')
mkdir -p results/starts logs
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"

