#!/bin/bash
#SBATCH --job-name=pcst-full-convergence
#SBATCH --partition=CPUonly
#SBATCH --account=research_vilenchik
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=96G
#SBATCH --time=23:50:00
#SBATCH --output=logs/full-%N-%j.out
#SBATCH --error=logs/full-%N-%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --ntasks=1 --cpus-per-task=40 python3 -u full_convergence.py --shard "$1" --shards 2 --workers 40
