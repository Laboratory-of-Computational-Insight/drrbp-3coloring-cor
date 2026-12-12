#!/bin/bash
#SBATCH --job-name=pcst-random-damping
#SBATCH --partition=CPUonly
#SBATCH --account=research_vilenchik
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=96G
#SBATCH --time=23:50:00
#SBATCH --output=logs/matched-%N-%j.out
#SBATCH --error=logs/matched-%N-%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --ntasks=1 --cpus-per-task=40 python3 -u random_damping_matched.py --shard "$1" --workers 40
