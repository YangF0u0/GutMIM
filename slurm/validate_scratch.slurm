#!/bin/bash
#SBATCH --job-name=gutmim_scratch_check
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
: "${GUTMIM_PYTHON:?Set the prepared Python executable}"
: "${GUTMIM_INSTALL_DIR:?Set an empty installation directory}"
: "${GUTMIM_PUBLISHED_MODEL:?Set the current reference model for a separate inference check}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="$GUTMIM_INSTALL_DIR"
"$GUTMIM_PYTHON" -m pip install --no-deps --no-build-isolation --target "$GUTMIM_INSTALL_DIR" ..
"$GUTMIM_PYTHON" ../tools/validate_scratch.py --tests ../tests --report ../validation/from_scratch.json
"$GUTMIM_PYTHON" ../tools/validate_model.py --model "$GUTMIM_PUBLISHED_MODEL" --report ../validation/reference_inference.json
