# Source at the root of an independent H2 workspace.
source src/c1env.sh
unset H1_ACTIVE C2_END MUJOCO_GL PYOPENGL_PLATFORM
export H2_ACTIVE=1 PYTHONDONTWRITEBYTECODE=1 MKL_DYNAMIC=FALSE OMP_DYNAMIC=FALSE BLIS_NUM_THREADS=1 LP_NUM_THREADS=1 MPLCONFIGDIR="$ROOT/cache"
export H2_CPU=$(python -c 'import os,pathlib as p;g=p.Path("/sys/fs/cgroup");v=lambda n,d:int((g/n).read_text()) if (g/n).exists() and (g/n).read_text().strip()!="max" else d;q=v("cpu/cpu.cfs_quota_us",-1);print(max(1,min(int(os.environ["C1_CPUS"]),q//v("cpu/cpu.cfs_period_us",100000) if q>0 else 8,v("memory.max",v("memory/memory.limit_in_bytes",16<<30))//(1<<30))))')
mkdir -p cache logs results

