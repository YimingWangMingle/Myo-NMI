#!/usr/bin/env bash
# Invoke from the isolated job root with H=A or H=B. Keep stdout in a per-run log.
set -eo pipefail
umask 077
source src/c2env.sh
set -u
phase="${1:?choose a C2 stage}"
if [ "${2:-}" = background ]; then
    name="c2-$H-$phase"
    [[ "$phase" =~ ^[a-z]+$ ]]
    if tmux has-session -t "=$name" 2>/dev/null; then exit 2; fi
    tmux new-session -d -s "$name" "cd '$PWD' && H='$H' bash src/c2run.sh '$phase' log"
    exit 0
fi
if [ "${2:-}" = log ]; then
    log="logs/$phase-$(date +%s)"
    remaining=$((C2_END-$(date +%s)))
    if [ "$remaining" -le 0 ]; then exit 124; fi
    status=0
    timeout --signal=TERM --kill-after=15s "$remaining" bash src/c2run.sh "$phase" </dev/null >"$log.log" 2>&1 || status=$?
    echo "$status" >"$log.exit"
    exit "$status"
fi
case "$phase" in
    preflight)
        test "$H" = A || test "$H" = B
        test "$C2_N" = 8
        python -m py_compile src/c2*.py
        python -m unittest test_c2
        ;;
    prepare)
        python -u src/c2banks.py
        if [ "$H" = A ]; then
            python -u src/c2switch.py
            python -u src/c2plots.py switch
        fi
        ;;
    partition)
        test "$H" = A
        python -u src/c2banks.py cross
        ;;
    probes)
        test "$H" = B
        python -u src/c2probe.py library
        python -u src/c2plots.py library
        python -u src/c2mechanics.py library
        ;;
    train)
        test -e results/diagnostics/baseline/summary.json
        test -e results/starts/train.json
        if [ "$H" = B ]; then test -e results/library/comparison.json; fi
        if [ ! -e results/human-finished.json ]; then python -u src/c2human.py; fi
        python -u src/c2final.py host
        ;;
    history)
        test "$H" = A
        python -u src/c2history.py
        ;;
    reference)
        test "$H" = A
        python -u src/c2film.py reference
        python -u src/c2excerpt.py
        ;;
    merge)
        test "$H" = A
        python -u src/c2final.py merge
        if ! cmp -s results/selected/human.npz seed/human.npz; then
            python -u src/c2probe.py review results/selected/human.npz
            python -u src/c2plots.py review
            python -u src/c2mechanics.py review
        fi
        if python -c "from c2common import get,R; raise SystemExit(int(get(R/'selection.json')['qualified']))"; then
            python -u src/c2film.py failure
        else
            echo "Passive guard reached. Recheck perturbation before locking human."
        fi
        ;;
    audit)
        if [ "$H" = A ]; then python -u src/c2outcomes.py; fi
        python -u src/c2audit.py
        ;;
    archive)
        # Run in foreground after all log files are closed.
        test -z "${2:-}"
        python src/c1archive.py create
        ;;
    *) echo "Unknown C2 phase" >&2; exit 2 ;;
esac
