#!/bin/bash
#SBATCH --job-name=pcst-preflight
#SBATCH --partition=CPUonly
#SBATCH --account=research_vilenchik
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/preflight-%N-%j.out
#SBATCH --error=logs/preflight-%N-%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --ntasks=1 --cpus-per-task=40 python3 -u full_convergence.py --preflight
