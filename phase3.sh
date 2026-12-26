#!/bin/bash
set -eu
s=$(cd "$(dirname "$0")" && pwd)
base="$1"
if [ "$H" = A ]; then mode=nominal; else mode=context; fi
if [ ! -s "$RUN/active/summary.json" ]; then
  python "$s/p0.py" active --models "$base"
fi
python "$s/derive.py" "$RUN/active"
time bash "$s/fit.sh" "$mode" "${mode}1" "$base" 0 .10

