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

# 1) Same parameters as previous drm_2link run, but L-BFGS only (no Adam)
run_job drm_2link_lbfgs_only \
    --dynamics drm_2link \
    --optimizer lbfgs \
    --n-train 2 \
    --n-data 100 \
    --n-phys 20000 \
    --w-data 1.0 \
    --w-phys 1.0 \
    --lbfgs-steps 5000 \
    --lbfgs-tol 1e-12 \
    --log-freq 200 \
    --device cuda

# 2) Same drm_2link parameters, Adam warm-up ONLY on round 1 (round 2 uses L-BFGS only)
run_job drm_2link_adam_round1_only \
    --dynamics drm_2link \
    --optimizer adam_lbfgs \
    --adam-first-round-only \
    --n-train 2 \
    --n-data 100 \
    --n-phys 20000 \
    --w-data 1.0 \
    --w-phys 1.0 \
    --adam-epochs 2000 \
    --lbfgs-steps 5000 \
    --lr 1e-3 \
    --log-freq 200 \
    --device cuda

# 3) Paper training schedule applied to drm_2link (comparing paper L-BFGS setup on URDF 2-link):
#    pure L-BFGS, N_train=2, N_data=100, N_phys=20000, up to 500,000 steps per round
#    with tolFun-style early stopping (1e-12) so converged rounds advance cleanly.
run_job drm_2link_comparing_paper \
    --dynamics drm_2link \
    --optimizer lbfgs \
    --n-train 2 \
    --n-data 100 \
    --n-phys 20000 \
    --w-data 1.0 \
    --w-phys 1.0 \
    --lbfgs-steps 500000 \
    --lbfgs-tol 1e-12 \
    --log-freq 1000 \
    --device cuda

echo "[$(date '+%Y-%m-%d %H:%M:%S')] All queued jobs finished."
