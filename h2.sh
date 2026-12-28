#!/usr/bin/env bash
# Run from the dedicated H2 directory. Supply H=A or B.
set -eo pipefail
umask 077
: "${H:?Choose H=A or B}"
export H
source src/h2env.sh
export H1_REF="${H1_REF:-$HOME/h1/results/selected}"
case $1 in
  status|verify|lease|receive) exec python src/h2run.py "$@" ;;
  lock) exec python src/h2plan.py lock ;;
  check|period|test) exec python src/h2prep.py "$@" ;;
  start|resume|extra|render|archive|analysis)
    name=$1
    shift
    if [[ $1 = background ]]; then
      shift
      printf -v cmd '%q ' env H="$H" H1_REF="$H1_REF" bash src/h2.sh "$name" "$@"
      tmux new-session -d -s "h2-$name" "$cmd >> logs/$name.log 2>&1"
      exit
    fi
    case $name in
      render) python src/h2media.py "$@" ;;
      analysis) python src/h2report.py "$@" ;;
      archive) python src/h2archive.py "$@" ;;
      *) python src/h2run.py "$name" "$@" ;;
    esac
    echo "FINISHED $name" ;;
  *) exit 2 ;;
esac
