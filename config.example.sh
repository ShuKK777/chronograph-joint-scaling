# Copy to local.sh on the controller. Keep this file private. Never add a token here.
# Each new experiment needs a fresh output directory and, for rsync, fresh REMOTE_BASE.
export DATA_DIR="$HOME/joint-inputs"
export OUTPUT_DIR="$HOME/joint-results/run01"
export REMOTE_BASE="joint-worker/run01"
export CPU_JOBS=4
# Set this to the activation file on every GPU host, if needed.
# export REMOTE_ENV="/opt/venvs/joint/bin/activate"
# Optional Hub source for the exact array bundle. Leave unset if using local files.
# export HF_DATASET="owner/dataset"
# export HF_REVISION="commit-sha"
# export FORCE_RSYNC=1
