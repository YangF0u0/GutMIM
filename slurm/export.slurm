#!/bin/bash
#SBATCH --job-name=gutmim_package_export
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
: "${GUTMIM_PYTHON:?Set GUTMIM_PYTHON to the Python executable in the prepared environment}"
: "${GUTMIM_EXPORT_ARGS:?Set GUTMIM_EXPORT_ARGS to a JSON file containing exporter arguments}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="../src${PYTHONPATH:+:${PYTHONPATH}}"
"$GUTMIM_PYTHON" ../tools/export_from_json.py "$GUTMIM_EXPORT_ARGS"
