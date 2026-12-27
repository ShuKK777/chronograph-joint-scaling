#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
source env.sh
rank="${1:-${NODE_RANK:-${SLURM_NODEID:-${GROUP_RANK:-${RANK:-}}}}}"
[[ "$rank" =~ ^[0-8]$ ]] && ((rank < JOINT_NODES)) || { echo "Expected rank 0..$((JOINT_NODES-1))"; exit 2; }
mkdir -p "$OUT"/{logs,nodes}
[[ ! -e "$OUT/DONE" ]] || { echo "Already complete $OUT"; exit 0; }
exec 9>"$OUT/node-$rank.lock"
flock -n 9 || { echo "Already running rank $rank"; exit 1; }
log=$(mktemp -d "$OUT/logs/node-$rank-XXXXXXXX")
echo "Rank $rank logs in $log"
trap 'touch "$OUT/nodes/$rank.failed"' ERR
if [[ -f "$OUT/nodes/$rank.failed" ]];then mv "$OUT/nodes/$rank.failed" "$log/previous_failure";fi
# Serialize downloads for a shared data root. Use one lock per input directory.
mkdir -p "$JOINT_V5"
if [[ ! -f "$JOINT_V5/bank/valid.npy" ]]; then
    (flock 8; python -B fetch.py) 8>"$OUT/download.lock"
else
    python -B fetch.py
fi
(flock 8; python -B cluster.py init "$OUT" "$rank") 8>"$OUT/metadata.lock"
cd "$OUT/source"
visible="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a devices <<< "$visible"
[[ "${#devices[@]}" == 8 ]]
wait_for() {
    local stage=$1 start=$SECONDS
    while true;do
        local count=0
        for ((j=0; j<JOINT_NODES; ++j));do
            if [[ -f "$OUT/nodes/$j.$stage" ]];then ((++count));fi
            if [[ -f "$OUT/nodes/$j.failed" && $((SECONDS-start)) -gt 300 ]]; then
                echo "Rank $j failed. Inspect $OUT/logs"; return 1
            fi
        done
        if ((count==JOINT_NODES));then return 0;fi
        if ((SECONDS-start > ${BARRIER_SECONDS:-259200}));then echo "Timed out at $stage";return 1;fi
        sleep 15
    done
}
if [[ ! -f "$OUT/nodes/$rank.trained" ]];then
    pids=()
    for slot in {0..7};do
        CUDA_VISIBLE_DEVICES="${devices[slot]}" python -Bu cluster.py train "$OUT" "$rank" "$slot" > "$log/train_$slot.log" 2>&1 &
        pids+=("$!")
    done
    rc=0
    for p in "${pids[@]}";do wait "$p" || rc=1;done
    if ((rc));then echo "Training failed. See $log";touch "$OUT/nodes/$rank.failed";exit 1;fi
    touch "$OUT/nodes/$rank.trained"
fi
if [[ "${TRAIN_ONLY:-0}" == 1 ]]; then exit 0;fi
wait_for trained
score=score.py
report=analysis.py
if [[ "${JSTUDY:-cn}" == focus || "${JSTUDY:-cn}" == indices* ]]; then score=market_report.py; report=market_report.py; fi
if [[ ! -f "$OUT/nodes/$rank.scored" ]];then
    # Scoring is by seed. The ninth host contributes training, with no ninth seed.
    if ((rank < 8)); then
        CUDA_VISIBLE_DEVICES="" python -Bu "$score" "$OUT" "$rank" > "$log/score.log" 2>&1
    fi
    touch "$OUT/nodes/$rank.scored"
fi
if [[ "$rank" == 0 ]];then
    wait_for scored
    CUDA_VISIBLE_DEVICES="" python -Bu "$report" "$OUT" > "$log/analysis.log" 2>&1
    if [[ "$report" == analysis.py ]]; then
        CUDA_VISIBLE_DEVICES="" python -Bu extrapolate.py "$OUT" "$OUT" >> "$log/analysis.log" 2>&1
    fi
    touch "$OUT/DONE"
    echo "Done: $OUT/REPORT.md"
fi
