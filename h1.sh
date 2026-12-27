#!/usr/bin/env bash
# Run from the root of the H1 job. All markers are private to H1.
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
export H="${H:-$(cat host)}"
[[ "$H" == A || "$H" == B ]]
source src/h1env.sh
set -u
ctl="$RUN/controls"
session="myo-h1-$H"
boot() {
    if tmux has-session -t "=$session" 2>/dev/null; then return 0; fi
    tmux new-session -d -s "$session" "bash -c 'export H=$H; bash src/h1.sh watch </dev/null >>logs/watch.log 2>&1; echo \$? >>logs/watch.exit'"
}
case "${1:-status}" in
 start|resume)
    test -f "$RUN/ready.json" && test -f "$RUN/throughput.json" && test -f "$RUN/preflight.ok" || exit 9
    if test "$1" = resume; then
        for s in PAUSE STOP HOLD; do if test -e "$ctl/$s";then mv "$ctl/$s" "$ctl/$s.$(date +%s)";fi;done
    fi
    test ! -e "$ctl/STOP" && test ! -e "$ctl/PAUSE" && test ! -e "$RUN/confirmed.json" || exit 13
    echo "$H" > host
    touch "$ctl/enabled"
    boot ;;
 watch)
    exec 9>"$RUN/watch.lock"
    flock -n 9 || exit 3
    parent=$$
    ( exec 9>&-
      while kill -0 "$parent" 2>/dev/null;do
          date +%s > "$RUN/heartbeat.tmp"
          mv "$RUN/heartbeat.tmp" "$RUN/heartbeat"
          sleep 45
      done ) &
    heartbeat=$!
    trap 'kill "$heartbeat" 2>/dev/null || true' EXIT
    while test -f "$ctl/enabled";do
        if test -f "$ctl/STOP" || test -f "$ctl/PAUSE";then break;fi
        start=$(date +%s)
        fail=0
        python -u src/h1run.py >>logs/train.log 2>&1 || fail=$?
        if test "$fail" = 0;then
            if test -f "$ctl/VERIFY" && ! test -e "$RUN/verdict.json";then continue;fi
            break
        fi
        python src/h1watch.py failure "$start" || break
        sleep 12
    done ;;
 wake)
    test -e "$ctl/enabled" && test ! -e "$ctl/STOP" && test ! -e "$ctl/PAUSE" && test ! -e "$ctl/HOLD" || exit 0
    if test -f "$RUN/candidate.json" && ! test -f "$ctl/VERIFY";then exit 0;fi
    if test -e "$RUN/verdict.json";then exit 0;fi
    boot ;;
 pause|stop)
    if test "$1" = stop;then touch "$ctl/STOP";else touch "$ctl/PAUSE";fi
    for i in $(seq 1 240); do
        if ! tmux has-session -t "=$session" 2>/dev/null;then echo "H1 $H saved"; exit 0;fi
        sleep 3
    done
    exit 6 ;;
 verify)
    test -f "$RUN/inbox/request.json"
    touch "$ctl/VERIFY" "$ctl/enabled"
    boot ;;
 status)
    python src/h1watch.py status ;;
 render)
    test -f "$RUN/selected/summary.json"
    python src/h1media.py final "$RUN/selected" "${2:-H1-$H}" </dev/null ;;
 archive)
    if test -e "$RUN/confirmed.json"; then python src/h1archive.py create
    else python src/h1archive.py snapshot; fi ;;
 reboot-hook)
    # Install a single scoped boot entry. Paused, stopped and confirmed jobs never resume automatically.
    command -v crontab >/dev/null
    if crontab -l >cache/previous.cron 2>cache/cron.err; then :; elif ! grep -q 'no crontab' cache/cron.err; then exit 1; fi
    if ! grep -Fq "# myo-h1-$H" cache/previous.cron;then
       { cat cache/previous.cron; echo "@reboot sleep 45 && cd '$ROOT' && H=$H /bin/bash src/h1.sh wake >>logs/boot.log 2>&1 # myo-h1-$H"; } | crontab -
    fi ;;
 disarm)
    if crontab -l >cache/current.cron 2>/dev/null && grep -Fq "# myo-h1-$H" cache/current.cron;then
      sed "/# myo-h1-$H\$/d" cache/current.cron | crontab -
    fi ;;
 *) echo "use start status pause resume stop verify render archive"; exit 2 ;;
esac
