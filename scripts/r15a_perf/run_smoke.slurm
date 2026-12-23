#!/bin/bash
#SBATCH --partition=hx1hdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --mem=14G
#SBATCH --time=00:04:00
#SBATCH --job-name=r15-smoke
#SBATCH --output=r15-smoke-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the unpacked smoke directory}"
PY="$(command -v "${PRA4SWPU_PYTHON:-python3}")"
module load compiler/gcc/12.2.0 compiler/dtk/25.04.2
DTK="${DTKROOT:-/public/software/compiler/dtk-25.04.2}"
g++ -O2 -shared -fPIC -std=c++17 -I "$DTK/.hyhal/include" -L "$DTK/lib" -Wl,-rpath,"$DTK/lib" -o libhsa_engine.so hsa_engine.cpp -lhsa-runtime64
unset PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=4
srun --ntasks=1 "$PY" -I -B hsa_smoke.py