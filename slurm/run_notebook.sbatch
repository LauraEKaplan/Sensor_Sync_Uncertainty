#!/bin/bash
#SBATCH --job-name=sensorsync
#SBATCH --output=outputs/slurm-%j.out
#SBATCH --error=outputs/slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --mail-type=END,FAIL

# ============================================================================
# Run one notebook for one condition and one kind of timing error.
#
# Usage (from the repository folder):
#   sbatch --export=ALL,NOTEBOOK=02_cnn_offset.ipynb,CONDITION=B,DESYNC=skew slurm/run_notebook.sbatch
#   add QUICK=1 for a quick run (four participants)
#   notebooks 00 and 04 take no CONDITION or DESYNC
# All 18 technique runs: slurm/submit_all.sh
# ============================================================================

module load anaconda/2025.06.0 2>/dev/null || true
source ~/.bashrc
conda activate /cluster/tufts/panettalab/lkapla09/conda_envs/sensorsync

cd "${SLURM_SUBMIT_DIR}" || exit 1
export GIW_DATA_FOLDER=/cluster/tufts/panettalab/lkapla09/data/Gaze-in-Wild

ARGUMENTS=("${NOTEBOOK:?set NOTEBOOK}")
[ -n "${CONDITION}" ] && ARGUMENTS+=(--condition "${CONDITION}")
[ -n "${DESYNC}" ] && ARGUMENTS+=(--desync "${DESYNC}")
[ "${QUICK}" = "1" ] && ARGUMENTS+=(--quick)

echo "================================================"
echo "Job ID:     ${SLURM_JOB_ID}"
echo "Node:       ${SLURM_NODELIST}"
echo "GPU:        $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"
echo "Run:        ${ARGUMENTS[*]}"
echo "Start time: $(date)"
echo "================================================"

python scripts/run_notebook.py "${ARGUMENTS[@]}"
STATUS=$?

echo "================================================"
echo "End time:   $(date)"
echo "Exit code:  ${STATUS}"
echo "================================================"
exit ${STATUS}
