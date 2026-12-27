# Start from an empty C2 job directory. All previous inputs stay read-only.
source src/c1env.sh
export PREVIOUS_C1="${PREVIOUS_C1:-$HOME/c1}"
export C2_END=$(python -c "import json;print(json.load(open('src/C2.json'))['stop_epoch'])")
export C2_N="$C1_CPUS"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export MPLCONFIGDIR="$ROOT/cache"
mkdir -p "$RUN"/{starts,diagnostics,train} logs cache
