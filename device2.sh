#!/bin/bash
set -eu
s=$(cd "$(dirname "$0")" && pwd)
if [ "$H" = A ]; then mode=nominal; else mode=context; fi
start="$RUN/${mode}1"
test -f "$start/complete"
mkdir -p "$RUN/seed3"
cp "$1"/{nominal,context,human}.{pt,npz} "$RUN/seed3/"
# Keep PPO and optimizer state from the latest accepted training block.
for ext in pt npz; do cp "$start/latest.$ext" "$RUN/seed3/$mode.$ext"; done
time bash "$s/fit.sh" "$mode" "${mode}2" "$RUN/seed3" 0 .10
