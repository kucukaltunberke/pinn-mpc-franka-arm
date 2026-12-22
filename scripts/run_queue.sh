#!/usr/bin/env bash
# Sequential training queue for pinn_mpc_project.
# Run in foreground:   bash scripts/run_queue.sh
# Run in background:   nohup bash scripts/run_queue.sh > outputs/queue_master.log 2>&1 &

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/berke/miniconda3/envs/deeplearn_course/bin/python}"
LOG_DIR="${PROJECT_DIR}/outputs/queue_logs"

mkdir -p "${LOG_DIR}"
cd "${PROJECT_DIR}" || exit 1

run_job() {
    local name="$1"
    shift
    echo "============================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting job: ${name}"
    echo "Command: ${PYTHON_BIN} scripts/train.py --run-name ${name} $*"
    echo "============================================================"
    "${PYTHON_BIN}" -u scripts/train.py --run-name "${name}" "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"
    local status=${PIPESTATUS[0]}
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Finished job: ${name} (exit=${status})"
}

# Pure L-BFGS on drm_2link in float64 with lbfgs-tol=0.0 (no premature float32 stall)
run_job drm_2link_paper_float64 \
    --dynamics drm_2link \
    --optimizer lbfgs \
    --n-train 2 \
    --n-data 100 \
    --n-phys 20000 \
    --w-data 1.0 \
    --w-phys 1.0 \
    --lbfgs-steps 50000 \
    --lbfgs-tol 0.0 \
    --log-freq 1000 \
    --dtype float64 \
    --device cuda

echo "[$(date '+%Y-%m-%d %H:%M:%S')] All queued jobs finished."
