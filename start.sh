#!/usr/bin/env bash
# One controller. Never transmit local.sh, hosts.txt, or the controller's Hub credentials.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
if [[ -f local.sh ]]; then source ./local.sh; fi
if [[ -n "${CONTROLLER_ENV:-}" ]]; then source "$CONTROLLER_ENV"; fi
case "${1:-start}" in
  start|resume) action=ssh ;;
  check) action=ssh-check ;;
  status) action=ssh-status ;;
  *) echo 'Usage: bash start.sh [check|start|resume|status] [hosts.txt]' >&2;exit 2 ;;
esac
case "${STUDIES:-benchmarks}" in
  all) studies=(cn us_equities us_etf focus indices indices_close) ;;
  benchmarks) studies=(indices indices_close) ;;
  independent) studies=(cn us_equities us_etf) ;;
  cn|us_equities|us_etf|focus|indices|indices_close) studies=("$STUDIES") ;;
  *) echo 'Unknown STUDIES' >&2;exit 2 ;;
esac
dest="${OUTPUT_DIR:-$HOME/joint-results/joint72-01}"
base="${REMOTE_BASE:-joint-worker/joint72-01}"
export DATA_DIR="${DATA_DIR:-$HOME/joint-seven-72}"
if [[ "$action" != ssh-status ]]; then
    mkdir -p "$dest"
    exec 7>"$dest/.suite"
    flock -n 7 || { echo 'A controller already owns this run';exit 1; }
    bash run.sh check
    unset HF_DATASET HF_REVISION
    signature=$({ printf 'nodes=%s\n' "${JOINT_NODES:-9}"; sha256sum $(cat CODE_FILES) "$DATA_DIR/INPUTS.sha256"; } | sha256sum | cut -d' ' -f1)
    if [[ -e "$dest/code.sha256" ]]; then
        [[ "$(cat "$dest/code.sha256")" == "$signature" ]] || { echo 'Code, inputs or node count changed. Use new output and remote directories.'; exit 2; }
    elif [[ "$action" == ssh ]]; then
        echo "$signature" > "$dest/code.sha256"
    fi
fi
for study in "${studies[@]}"; do
    echo "Study $study ($action)"
    export JSTUDY="$study" OUTPUT_DIR="$dest/$study" REMOTE_BASE="$base/$study"
    source env.sh
    if [[ "$action" == ssh-check ]]; then export OUT="$dest/.preflight"; fi
    python -Bu ssh_cluster.py "$action" "${2:-hosts.txt}"
    if [[ "$action" == ssh-check ]]; then break; fi
    if [[ "$action" == ssh ]]; then
        test -s "$OUT/REPORT.md" && test -f "$OUT/DONE" || exit 1
    fi
done
