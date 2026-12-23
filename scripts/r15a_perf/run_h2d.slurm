#!/bin/bash
#SBATCH --partition=hx1hdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --mem=14G
#SBATCH --time=00:05:00
#SBATCH --job-name=r15-h2d
#SBATCH --output=r15-h2d-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the unpacked h2d directory}"
PY="$(command -v "${PRA4SWPU_PYTHON:-python3}")"
module load compiler/gcc/12.2.0 compiler/dtk/25.04.2
unset PYTHONHOME PYTHONPATH
"$PY" -I -B q17h2d3.py > "r15-h2d-${SLURM_JOB_ID}.json"
cat "r15-h2d-${SLURM_JOB_ID}.json"