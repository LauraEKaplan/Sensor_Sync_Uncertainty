#!/bin/bash
# Step 5 check: notebook 00 builds the fast copies of all recordings, then quick runs of 01, 02 and 03
# (condition A, offset) start once it has succeeded. Confirms the environment, data paths and GPUs work,
# and shows how long each technique takes.
mkdir -p outputs
AUDIT=$(sbatch --parsable --partition=batch --time=01:00:00 --job-name=check-00 \
        --export=ALL,NOTEBOOK=00_data_audit.ipynb slurm/run_notebook.sbatch)
echo "submitted notebook 00 as job ${AUDIT}"
sbatch --dependency=afterok:${AUDIT} --partition=batch --time=01:00:00 --job-name=check-01 \
       --export=ALL,NOTEBOOK=01_physics_vor_fit.ipynb,CONDITION=A,DESYNC=offset,QUICK=1 slurm/run_notebook.sbatch
for NOTEBOOK in 02_cnn_offset 03_neural_operator; do
  sbatch --dependency=afterok:${AUDIT} --partition=gpu --gres=gpu:1 --time=02:00:00 --job-name="check-${NOTEBOOK:0:2}" \
         --export=ALL,NOTEBOOK=${NOTEBOOK}.ipynb,CONDITION=A,DESYNC=offset,QUICK=1 slurm/run_notebook.sbatch
done
squeue -u "$USER" -o "%i %j %T %M %R"
