#!/bin/bash
# =============================================================================
# NeMo Curator — SLURM submit script (bare-metal, using uv)
#
# Runs the slurm demo pipeline across multiple nodes using SlurmRayClient.
# Uses `uv run` to execute with the correct project dependencies without
# requiring a system Python installation on compute nodes.
#
# Prerequisites:
#   - uv installed (https://docs.astral.sh/uv/getting-started/installation/)
#   - NeMo Curator source checked out on a shared filesystem
#   - Shared filesystem accessible from all nodes (e.g. Lustre, NFS)
#
# If your cluster has Pyxis/enroot, submit_container.sh can run an image
# available to every allocated node through a registry or shared image path.
#
# Usage:
#   mkdir -p logs   # Slurm needs the log directory to exist before the job starts
#   sbatch tutorials/slurm/submit.sh
#
# Override resources without editing this file:
#   sbatch --nodes=1 --gpus-per-node=2 tutorials/slurm/submit.sh
#   sbatch --nodes=1 --gpus-per-node=8 tutorials/slurm/submit.sh
#   sbatch --nodes=2 --gpus-per-node=2 tutorials/slurm/submit.sh
#   sbatch --nodes=2 --gpus-per-node=8 tutorials/slurm/submit.sh
# =============================================================================

#SBATCH --job-name=curator-slurm-demo
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm_demo_%j.log
#SBATCH --error=logs/slurm_demo_%j.log

set -euo pipefail

# Root of the NeMo Curator checkout. sbatch runs a copy of this script from a spool
# directory, so default to the submit directory (submit from the repo root) and
# fall back to the script location outside Slurm. Set CURATOR_DIR to override.
CURATOR_DIR="${CURATOR_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"

# Shared directory for Ray port broadcast — must be visible to ALL nodes.
# On most clusters /tmp is node-local, so we use a path on the shared FS.
export RAY_PORT_BROADCAST_DIR="${CURATOR_DIR}/logs"
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID}"
# Ray 2.61+ turns on token authentication by default; see the README to keep it on.
export RAY_AUTH_MODE="${RAY_AUTH_MODE:-disabled}"

# uv cache — set to a shared location to avoid re-downloading on each node
export UV_CACHE_DIR="${UV_CACHE_DIR:-${HOME}/.cache/uv}"

echo "=================================================="
echo "  NeMo Curator — SLURM Demo"
echo "=================================================="
echo "  Job ID    : ${SLURM_JOB_ID}"
echo "  Nodes     : ${SLURM_JOB_NODELIST} (${SLURM_JOB_NUM_NODES} nodes)"
echo "  GPUs/node : ${SLURM_GPUS_ON_NODE:-none}"
echo "  CPUs/node : ${SLURM_CPUS_ON_NODE:-N/A}"
echo "  Dir       : ${CURATOR_DIR}"
echo "=================================================="

mkdir -p logs

srun \
    --ntasks-per-node=1 \
    bash -c "
cd '${CURATOR_DIR}'
export RAY_TMPDIR=/tmp/ray_\${SLURM_JOB_ID}
export RAY_PORT_BROADCAST_DIR='${CURATOR_DIR}/logs'
echo \"[\$(hostname)] SLURM_NODEID=\${SLURM_NODEID} python=\$(uv run python --version 2>&1)\"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null \
    | sed \"s/^/  [\$(hostname)] GPU /\" || echo \"  [\$(hostname)] no GPUs\"
uv run python '${CURATOR_DIR}/tutorials/slurm/pipeline.py' \
    --slurm \
    --num-tasks 80
"

echo "=================================================="
echo "  DONE"
echo "=================================================="
