#!/bin/bash
#SBATCH --partition=hx1hdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --mem=14G
#SBATCH --time=00:08:00
#SBATCH --job-name=r15-phase
#SBATCH --output=r15-phase-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the unpacked phase probe directory}"
[[ $# == 2 ]] || { echo "args: R15A.zip /path/to/data.npy"; exit 2; }
PY="$(command -v "${PRA4SWPU_PYTHON:-python3}")"
module load compiler/gcc/12.2.0 compiler/dtk/25.04.2
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=4
"$PY" -I -B -c 'import sys,numpy; assert sys.version_info[:2]==(3,11)'
srun --ntasks=1 "$PY" -I -B phase_probe.py --r15a "$1" --data "$2" --out "r15-phase-${SLURM_JOB_ID}.json"