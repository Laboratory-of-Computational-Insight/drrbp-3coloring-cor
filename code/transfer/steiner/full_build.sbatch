#!/bin/bash
#SBATCH --job-name=pcst-linux-build
#SBATCH --partition=CPUonly
#SBATCH --account=research_vilenchik
#SBATCH --nodelist=hpc-apps2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=logs/build-%j.out
#SBATCH --error=logs/build-%j.err
set -euo pipefail
python3 -u build_linux.py
