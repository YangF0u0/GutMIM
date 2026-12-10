#!/bin/bash
#SBATCH --job-name=gutmim_package_check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
: "${GUTMIM_PYTHON:?Set GUTMIM_PYTHON to the Python executable in the prepared environment}"
: "${GUTMIM_MODEL:?Set GUTMIM_MODEL to a portable inference bundle}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="../src${PYTHONPATH:+:${PYTHONPATH}}"
"$GUTMIM_PYTHON" -m unittest discover -s ../tests -v
"$GUTMIM_PYTHON" ../tools/validate_model.py --model "$GUTMIM_MODEL"
