#!/bin/bash
#SBATCH --partition=hx1hdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --mem=14G
#SBATCH --time=00:08:00
#SBATCH --job-name=r15-dice
#SBATCH --output=r15-dice-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the unpacked dice directory}"
[[ $# == 3 ]] || { echo "args: R15A.zip /path/to/data.npy /path/to/labels.npy"; exit 2; }
PY="$(command -v "${PRA4SWPU_PYTHON:-python3}")"
module load compiler/gcc/12.2.0 compiler/dtk/25.04.2
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=4
"$PY" -I -B q17dice4.py "$1" "$2" "$3" "r15-dice-${SLURM_JOB_ID}.json"
cat "r15-dice-${SLURM_JOB_ID}.json"