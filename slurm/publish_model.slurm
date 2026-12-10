#!/bin/bash
#SBATCH --job-name=gutmim_model_publish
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
: "${GUTMIM_EXPORT_ARGS:?Set the private export settings file}"
: "${GUTMIM_SOURCE_ROOT:?Set the trusted source-code directory}"
: "${GUTMIM_MODEL:?Set the new inference-bundle directory}"
: "${GUTMIM_INSTALL_DIR:?Set an empty package installation directory}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONPATH="$GUTMIM_INSTALL_DIR"
"$GUTMIM_PYTHON" -m pip install --no-deps --no-build-isolation --target "$GUTMIM_INSTALL_DIR" ..
"$GUTMIM_PYTHON" -c 'import os, pathlib, gutmim; assert pathlib.Path(gutmim.__file__).resolve().is_relative_to(pathlib.Path(os.environ["GUTMIM_INSTALL_DIR"]).resolve())'
"$GUTMIM_PYTHON" -m unittest discover -s ../tests -v
"$GUTMIM_PYTHON" ../tools/export_from_json.py "$GUTMIM_EXPORT_ARGS"
mkdir -p ../validation
"$GUTMIM_PYTHON" ../tools/validate_model.py --model "$GUTMIM_MODEL" --report ../validation/inference.json --source-settings "$GUTMIM_EXPORT_ARGS" --source-root "$GUTMIM_SOURCE_ROOT"
