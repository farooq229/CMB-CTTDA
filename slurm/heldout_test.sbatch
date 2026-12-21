#!/bin/bash
# MZ feature-cache evaluation as one SLURM array: 3 datasets x 3 values of k = 9 tasks, each with seeds 40-42.
# Adapt the partition/account lines and the two paths to your cluster, then:  sbatch slurm/heldout_test.sbatch
#SBATCH --job-name=cmb-test
#SBATCH --array=0-8
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --output=logs/cmb-test-%A-%a.out
set -euo pipefail
REPO=$PWD                 # root of this repository
FEATS=$PWD/feats          # pu.npz, mcc5.npz, mcc5order.npz from scripts/extract_features.py
DS=(pu mcc5 mcc5order); KS=(5 10 20)
D=${DS[$((SLURM_ARRAY_TASK_ID / 3))]}; K=${KS[$((SLURM_ARRAY_TASK_ID % 3))]}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python "$REPO/scripts/run_protocol.py" --features "$FEATS/$D.npz" --dataset "$D" --shots "$K" --seeds 40 41 42 --arms paper --out "$REPO/results/heldout-$D-k$K.json"
