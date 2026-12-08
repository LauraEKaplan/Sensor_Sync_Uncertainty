#!/bin/bash
#SBATCH --job-name=sensorsync-env
#SBATCH --output=outputs/slurm-%j.out
#SBATCH --error=outputs/slurm-%j.err
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --mail-type=END,FAIL

# ============================================================================
# Build the sensorsync conda environment on the Tufts cluster.
# Same Python and package versions as the sp2026 environment, plus pandas, pyarrow, nbclient and nbformat.
# Runs as a job because Tufts asks that no software runs on the login nodes.
#
# Usage (from the repository folder):
#   mkdir -p outputs
#   sbatch slurm/build_environment.sbatch
# ============================================================================

ENVIRONMENT=/cluster/tufts/panettalab/lkapla09/conda_envs/sensorsync

module load anaconda/2025.06.0 2>/dev/null || true
source ~/.bashrc

echo "================================================"
echo "Job ID:     ${SLURM_JOB_ID}"
echo "Node:       ${SLURM_NODELIST}"
echo "Building:   ${ENVIRONMENT}"
echo "Start time: $(date)"
echo "================================================"

set -e
conda create -y -p "${ENVIRONMENT}" python=3.11
"${ENVIRONMENT}/bin/pip" install --no-cache-dir --index-url https://download.pytorch.org/whl/cu129 torch==2.11.0
"${ENVIRONMENT}/bin/pip" install --no-cache-dir numpy==2.4.3 scipy==1.17.1 matplotlib==3.10.8 tqdm==4.67.3 \
    ipykernel==7.2.0 pandas pyarrow nbclient nbformat
"${ENVIRONMENT}/bin/python" -m ipykernel install --user --name sensorsync --display-name "Python (sensorsync)"
"${ENVIRONMENT}/bin/python" -c "import torch, numpy, scipy, pandas, pyarrow, matplotlib; print('torch', torch.__version__, '| pandas', pandas.__version__, '| pyarrow', pyarrow.__version__)"

echo "================================================"
echo "End time:   $(date)"
echo "================================================"
