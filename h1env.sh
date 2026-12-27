# H1 has its own stop controls. Never source a historical optimizer scheduler.
source src/c1env.sh
export H1_ACTIVE=1 H1_CPU="$C1_CPUS" C2_N="$C1_CPUS" PYTHONDONTWRITEBYTECODE=1
export MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE BLIS_NUM_THREADS=1 LP_NUM_THREADS=1 MPLCONFIGDIR="$ROOT/cache"
unset MUJOCO_GL PYOPENGL_PLATFORM C2_END
mkdir -p "$RUN"/{starts,controls,rounds,checkpoints} cache logs
