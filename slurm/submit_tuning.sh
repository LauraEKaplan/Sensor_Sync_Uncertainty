#!/bin/bash
# Choose the learned techniques' settings before the full runs (see DECISIONS.md).
# Each job trains one model on participants never used for testing (condition B, offset)
# and saves its best validation loss to results/<notebook>/B__offset__*/tables/tuning__*.csv
mkdir -p outputs
for WIDTH in 16 32 64; do
  for RATE in 0.0003 0.001 0.003; do
    sbatch --partition=gpu --gres=gpu:1 --time=03:00:00 --job-name="tune02-w${WIDTH}-lr${RATE}" \
           --export=ALL,NOTEBOOK=02_cnn_offset.ipynb,CONDITION=B,DESYNC=offset,SETTINGS="TUNING_RUN=True;LAYER_WIDTH=${WIDTH};LEARNING_RATE=${RATE};ENSEMBLE_SIZE=1" \
           slurm/run_notebook.sbatch
  done
done
for WIDTH in 16 24 48; do
  for WAVES in 32 64 128; do
    sbatch --partition=gpu --gres=gpu:1 --time=03:00:00 --job-name="tune03-w${WIDTH}-k${WAVES}" \
           --export=ALL,NOTEBOOK=03_neural_operator.ipynb,CONDITION=B,DESYNC=offset,SETTINGS="TUNING_RUN=True;WIDTH=${WIDTH};WAVES_KEPT=${WAVES};ENSEMBLE_SIZE=1" \
           slurm/run_notebook.sbatch
  done
done
# Operator learning rate, at the chosen width and waves (the first search used 0.001 throughout).
for RATE in 0.0003 0.001 0.003; do
  sbatch --partition=gpu --gres=gpu:1 --time=03:00:00 --job-name="tune03-lr${RATE}" \
           --export=ALL,NOTEBOOK=03_neural_operator.ipynb,CONDITION=B,DESYNC=offset,SETTINGS="TUNING_RUN=True;WIDTH=16;WAVES_KEPT=64;LEARNING_RATE=${RATE};ENSEMBLE_SIZE=1" \
           slurm/run_notebook.sbatch
done
squeue -u "$USER" -o "%i %j %T %M %R"
