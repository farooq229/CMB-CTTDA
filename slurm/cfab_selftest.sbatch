#!/bin/bash
# Optional 1-minute smoke test of the code on Madar (synthetic signals, random tiny UniFreq, CPU):  sbatch slurm/cfab_selftest.sbatch
#SBATCH --job-name=cfab-st
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/cfab-selftest-%j.out
python cmb/paper2/run_cfab.py selftest --fmctta "$HOME/FMCTTA"
