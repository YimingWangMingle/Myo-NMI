#!/bin/bash
# Use the same signed-off lock hash on the two hosts.
set -euo pipefail
s=$(cd "$(dirname "$0")" && pwd)
models=$1
expected=$2
echo "$expected  $models/lock.json" | sha256sum -c -
python - "$s" "$models" <<'PY'
import sys,hashlib,json
from pathlib import Path
s,models=map(Path,sys.argv[1:])
lock=json.loads((models/'lock.json').read_text())
for name,sha in lock['source'].items():
    assert hashlib.sha256((s/name).read_bytes()).hexdigest()==sha,name
PY
date -u +%FT%TZ > "$RUN/blind-start"
time python "$s/p0.py" final --models "$models"
python "$s/derive.py" "$RUN/final"
test "$(cat "$RUN/final/checks.ok")" = 75
date -u +%FT%TZ > "$RUN/blind-end"
touch "$RUN/final/verified"

