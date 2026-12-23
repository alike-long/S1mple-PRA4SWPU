#!/bin/bash
#SBATCH --partition=hx1hdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --mem=14G
#SBATCH --time=00:15:00
#SBATCH --job-name=r15-agent
#SBATCH --output=r15-agent-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the unpacked candidate directory}"
[[ $# == 2 ]] || { echo "args: R15A.zip /path/to/data.npy"; exit 2; }
PY="$(command -v "${PRA4SWPU_PYTHON:-python3}")"
module load compiler/gcc/12.2.0 compiler/dtk/25.04.2
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=4
srun --ntasks=1 "$PY" -I -B run_agent_candidates.py "$1" "$2" "r15-agent-${SLURM_JOB_ID}.json"
