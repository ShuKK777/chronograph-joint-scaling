#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
source env.sh
prepare() {
    bash -n node.sh
    python -B -c 'import torch; print(torch.__version__,torch.version.cuda)'
    JSTUDY=cn CUDA_VISIBLE_DEVICES="" python -B -m unittest -v test_joint test_cluster test_markets
    JSTUDY=cn CUDA_VISIBLE_DEVICES="" python -B cluster.py audit
    JSTUDY=focus CUDA_VISIBLE_DEVICES="" python -B cluster.py audit
    python -B fetch.py
    JSTUDY=cn python -B markets.py
    for study in indices indices_close; do
        JSTUDY="$study" CUDA_VISIBLE_DEVICES="" python -B cluster.py audit
        JSTUDY="$study" CUDA_VISIBLE_DEVICES="" python -B -m unittest -v test_indices
    done
    python -B index_protocol.py
}
case "${1:-}" in
    check) prepare ;;
    slurm)
        prepare
        # sbatch can use a partition/account supplied on the command line.
        shift
        sbatch --nodes="$JOINT_NODES" --ntasks="$JOINT_NODES" --ntasks-per-node=1 --gpus-per-node=8 --cpus-per-task=16 \
            --job-name=joint-scaling --chdir="$PWD" --export=ALL "$@" \
            --wrap='srun --kill-on-bad-exit=1 --nodes="$JOINT_NODES" --ntasks="$JOINT_NODES" --ntasks-per-node=1 --gpus-per-task=8 bash node.sh'
        ;;
    srun)
        prepare
        srun --kill-on-bad-exit=1 --nodes="$JOINT_NODES" --ntasks="$JOINT_NODES" --ntasks-per-node=1 --gpus-per-task=8 bash node.sh
        ;;
    node)
        exec bash node.sh "${2:-}"
        ;;
    ssh-status) python -Bu ssh_cluster.py ssh-status "${2:-hosts.txt}" ;;
    ssh|ssh-check)
        prepare
        python -Bu ssh_cluster.py "$1" "${2:-hosts.txt}"
        ;;
    status)
        python -B status.py "$OUT"
        ;;
    *) echo 'Usage: bash run.sh check | slurm [sbatch flags] | srun | ssh hosts.txt | node [0-8] | status';exit 2;;
esac
