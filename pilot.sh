#!/usr/bin/env bash
# Run from the experiment directory. The input actor is always copied before use.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
: "${M4R_LITE:?set the private kit path}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MUJOCO_GL=${MUJOCO_GL:-egl}
human=${1:?human actor .npz}
run=${2:?run directory}
mkdir -p "$run"
if test -f "$run/human.npz"; then
    cmp "$human" "$run/human.npz"
else
    cp "$human" "$run/human.npz"
    cp "${human%.npz}.pt" "$run/human.pt"
fi
cd "$run"
python "$src/starts_bank.py" human.npz dev dev.npz
python "$src/starts_bank.py" human.npz train train.npz
train_device() {
    local stage=$1
    local budget=$2
    shift 2
    local opts=()
    if test -f "$stage/latest.pt"; then
        opts+=(--resume "$stage/latest.pt")
    fi
    python "$src/train.py" "$stage" "$stage" --human human.npz --bank train.npz --dev dev.npz \
        --steps "$budget" --save 50000 --seed 5601 "${opts[@]}" "$@"
}
train_device nominal "${NOMINAL_STEPS:-50000}"
python - <<'PY'
import json
from pathlib import Path
rec = json.loads(Path('nominal/training.jsonl').read_text().splitlines()[-1])
assert any(d[0]>=5 and .81<=d[1]<=.99 and d[2]<=50 and d[3]==0 and d[4]>.01 and d[5]>=4 and not d[6] for d in rec['dev']), 'nominal validation failed'
PY
train_device context "${CONTEXT_STEPS:-50000}" --nominal nominal/latest.pt
bash "$src/demo.sh" .
