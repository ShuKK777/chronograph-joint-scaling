# Source after cd into the portable repository.
if [[ -n "${PYTHONOPTIMIZE:-}" && "$PYTHONOPTIMIZE" != 0 ]]; then
    echo 'Disable PYTHONOPTIMIZE so the study checks can run.' >&2
    exit 2
fi
export JOINT_NODES="${JOINT_NODES:-9}"
[[ "$JOINT_NODES" =~ ^[89]$ ]] || { echo 'JOINT_NODES must be 8 or 9' >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JOINT_V5="$(realpath -m "${DATA_DIR:-$PWD/../inputs}")"
export OUT="$(realpath -m "${OUTPUT_DIR:-$PWD/../h20-run}")"
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/joint-${UID}-${SLURM_JOB_ID:-manual}/numba"
export CUDA_CACHE_PATH="${NUMBA_CACHE_DIR%/*}/cuda"
mkdir -p "$NUMBA_CACHE_DIR" "$CUDA_CACHE_PATH"
