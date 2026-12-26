#!/bin/bash
set -euo pipefail
s=$(cd "$(dirname "$0")" && pwd)
: "${RUN:?}" "${DELIVERY:?}"
if [[ $1 == --trial ]]; then exec python "$s/p0r_conf.py" train "$2"; fi
mode=$1
out="$RUN/$2"
base=$3
lateral=$4
cost=$5
feature=${6:-1.25}
resume="$base/$mode.pt"
start=$(python -c 'import torch,sys; print(torch.load(sys.argv[1],weights_only=True,map_location="cpu")["step"])' "$resume")
budget=${7:-65536}
stop=$((start+budget))
mkdir -p "$out"
if [ -s "$out/latest.pt" ]; then resume="$out/latest.pt"; fi
date -u +%FT%TZ >> "$out/clock"
python "$s/train.py" "$mode" "$out" --resume "$resume" --steps "$stop" --save 16384 \
    ${8:-} --origin-step "$start" --input-speed "$feature" --p0 --lateral "$lateral" --load-cost "$cost" \
    --workers 8 --chunk 512 --batch 512 --seed 5601 --validate 90 \
    --bank "$DELIVERY/starts/train.npz" --dev "$DELIVERY/starts/dev.npz" \
    --human "$base/human.npz" --nominal "$base/nominal.pt"
python - "$out" "$stop" "$budget" <<'PY'
import json,sys,torch
from pathlib import Path
out=Path(sys.argv[1])
last=torch.load(out/'latest.pt',weights_only=True,map_location='cpu')
assert last['step']==int(sys.argv[2])
assert len(list(out.glob('dev*/*/ok')))==6*int(sys.argv[3])//16384
assert len([l for l in (out/'training.jsonl').read_text().splitlines() if 'dev' in json.loads(l)])==int(sys.argv[3])//16384
PY
date -u +%FT%TZ >> "$out/clock"
touch "$out/complete"
