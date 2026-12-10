#!/bin/bash
#SBATCH --job-name=gutmim_keystoneness_check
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
: "${GUTMIM_MODEL:?Set the inference-bundle directory}"
: "${GUTMIM_SOURCE_ROOT:?Set the trusted research source for formula comparison}"
: "${GUTMIM_INSTALL_DIR:?Set an empty package installation directory}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="$GUTMIM_INSTALL_DIR"
"$GUTMIM_PYTHON" -m pip install --no-deps --no-build-isolation --target "$GUTMIM_INSTALL_DIR" ..
"$GUTMIM_PYTHON" ../tools/validate_keystoneness.py --model "$GUTMIM_MODEL" --source-root "$GUTMIM_SOURCE_ROOT" --tests ../tests --report ../validation/keystoneness.json
