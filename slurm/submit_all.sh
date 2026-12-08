#!/bin/bash
# Submit all 24 technique runs: 3 notebooks x 2 conditions x 3 kinds of timing error, plus the CNN
# trained on every delay (0-1 s, the main comparison) for each condition and timing error.
# Condition A first (the control), then condition B (the main test).
# 01 runs on the CPU partition; 02 and 03 take any free GPU.
# Run from the repository folder after submit_check.sh has finished (it builds the fast copies).
# Add QUICK=1 before the command for quick runs:  QUICK=1 bash slurm/submit_all.sh
mkdir -p outputs
for CONDITION in A B; do
  for DESYNC in offset skew jitter; do
    for NOTEBOOK in 01_physics_vor_fit 02_cnn_offset 03_neural_operator; do
      if [ "${NOTEBOOK}" = "01_physics_vor_fit" ]; then RESOURCES="--partition=batch"; else RESOURCES="--partition=gpu --gres=gpu:1"; fi
      sbatch ${RESOURCES} --job-name="${NOTEBOOK:0:2}-${CONDITION}-${DESYNC}" \
             --export=ALL,NOTEBOOK=${NOTEBOOK}.ipynb,CONDITION=${CONDITION},DESYNC=${DESYNC},QUICK=${QUICK:-0} \
             slurm/run_notebook.sbatch
    done
    sbatch --partition=gpu --gres=gpu:1 --job-name="02w-${CONDITION}-${DESYNC}" \
           --export=ALL,NOTEBOOK=02_cnn_offset.ipynb,CONDITION=${CONDITION},DESYNC=${DESYNC},QUICK=${QUICK:-0},SETTINGS="TRAINING_DELAY_MAX_SECONDS=1.0" \
           slurm/run_notebook.sbatch
  done
done
squeue -u "$USER" -o "%i %j %T %M %R"
