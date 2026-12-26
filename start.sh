#!/usr/bin/env bash
# SSH controller, one invocation for all 64 workers.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
if [[ -f local.sh ]];then source ./local.sh; fi
if [[ -n "${CONTROLLER_ENV:-}" ]];then source "$CONTROLLER_ENV";fi
case "${1:-start}" in
    check) exec bash run.sh ssh-check "${2:-hosts.txt}" ;;
    start|resume) exec bash run.sh ssh "${2:-hosts.txt}" ;;
    status) exec bash run.sh ssh-status "${2:-hosts.txt}" ;;
    *) echo 'Usage: bash start.sh [check|start|resume|status] [hosts.txt]' >&2;exit 2;;
esac
