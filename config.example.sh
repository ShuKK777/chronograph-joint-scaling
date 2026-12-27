# Copy to local.sh on the controller. Keep this file private. Never add a token here.
# Each new experiment needs a fresh output directory and, for rsync, fresh REMOTE_BASE.
export DATA_DIR="$HOME/joint-seven-72"
export OUTPUT_DIR="$HOME/joint-results/joint72-01"
export REMOTE_BASE="joint-worker/joint72-01"
export JOINT_NODES=9
export CPU_JOBS=4
export HF_HUB_DOWNLOAD_TIMEOUT=180
# Set this to the activation file on every GPU host, if needed.
# export REMOTE_ENV="/opt/venvs/joint/bin/activate"
# Optional Hub source for the exact array bundle. Leave unset if using local files.
# export HF_DATASET="owner/dataset"
# export HF_REVISION="commit-sha"
# export FORCE_RSYNC=1

# all, benchmarks, indices, indices_close, independent, focus, cn, us_equities, or us_etf
export STUDIES=benchmarks
