#!/usr/bin/env bash
# Screen all six development sources, retaining failed trajectories.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
: "${M4R_LITE:?set the private kit path}"
export MUJOCO_GL=${MUJOCO_GL:-egl} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "${1:?pilot run directory}"
ckpt=$(readlink -f "${2:-context/latest.npz}")
tag=$(basename "$ckpt" .npz)
screen_start() {
    local index=$1 target
    for seconds in 5 30 90; do
        target="demo-$tag-$index-$seconds"
        python "$src/evaluate.py" human.npz "$ckpt" dev.npz "$target" --index "$index" --seconds "$seconds" || return $?
        if [ "$seconds" != 5 ]; then
            python "$M4R_LITE/tools/pilot.py" --check "$target/rollout.csv" --seconds "$seconds" --mode correct > "$target/audit.json" || return $?
        fi
    done
}
pids=()
for i in 0 1 2 3 4 5; do
    screen_start "$i" >"screen-$tag-$i.txt" 2>&1 &
    pids+=("$!")
done
chosen=
for i in 0 1 2 3 4 5; do
    if wait "${pids[$i]}"; then
        if [ -z "$chosen" ]; then chosen="demo-$tag-$i-90"; fi
    else
        status=$?
        if [ "$status" != 2 ]; then tail -10 "screen-$tag-$i.txt"; exit "$status"; fi
    fi
    echo "$i" "$(tail -1 "screen-$tag-$i.txt")"
done
test -n "$chosen" || { echo 'No qualifying demonstration'; exit 2; }
echo "$chosen" > "selected-$tag.txt"
echo "selected $chosen"
python "$src/video.py" "$chosen"
