#!/bin/bash
#SBATCH --job-name=gutmim_user_training
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
: "${GUTMIM_PYTHON:?Set the Python executable with GutMIM installed}"
: "${GUTMIM_TRAIN_CONFIG:?Set the user training JSON configuration}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
"$GUTMIM_PYTHON" -m gutmim.train_cli --config "$GUTMIM_TRAIN_CONFIG"
