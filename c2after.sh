#!/bin/bash
# Run after a named upstream tmux task has produced its exit marker.
set -euo pipefail
job="$1"
shift
while [ ! -f "logs/$job.exit" ]; do
  if [ "$(date +%s)" -ge "$((C2_END-1320))" ]; then exit 124; fi
  sleep 30
done
test "$(cat "logs/$job.exit")" = 0
exec "$@"
