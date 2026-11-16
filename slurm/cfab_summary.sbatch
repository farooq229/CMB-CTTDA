#!/bin/bash
# Readout of the CFA-Bank test (CPU, 1 minute). Submit with:  sbatch --dependency=afterany:<array job id> slurm/cfab_summary.sbatch
#SBATCH --job-name=cfab-sum
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/cfab-summary-%j.out
python cmb/paper2/run_cfab.py summary --out "$PWD/results/paper2"
