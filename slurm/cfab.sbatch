#!/bin/bash
# CFA-Bank (paper 2) held-out test: 3 UniFreq variants x 3 datasets x 9 (k, seed) tasks = 81 GPU array tasks.
# Edit the six paths below once, then submit from the repository root:   sbatch slurm/cfab.sbatch
#SBATCH --job-name=cfab
#SBATCH --array=0-80
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/cfab-%A-%a.out
##SBATCH --partition=gpu          # uncomment / change if Madar needs an explicit GPU partition
FMCTTA=$HOME/FMCTTA                                   # clone of the FMCTTA code base (commit dd476d1, as in paper 1)
CKPT=$HOME/ckpt                                       # $CKPT/UniFreq-base, $CKPT/UniFreq-small, $CKPT/UniFreq-tiny
FEATS=$PWD/feats                                      # $FEATS/<variant>/{pu,mcc5,mcc5order}.npz (encoder-size study caches)
MAT_PU="$HOME/data/PU*.mat"                           # MAT files the caches were extracted from (glob; ':' separates several)
MAT_MCC5="$HOME/data/MCC5*motor*.mat"
MAT_MCC5ORDER="$HOME/data/MCC5*order*.mat"
VS=(base small tiny); DS=(pu mcc5 mcc5order); MATS=("$MAT_PU" "$MAT_MCC5" "$MAT_MCC5ORDER")
I=$SLURM_ARRAY_TASK_ID; V=${VS[$((I / 27))]}; J=$(((I % 27) / 9)); D=${DS[$J]}; T=$((I % 9))
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p logs
python cmb/paper2/run_cfab.py task --dataset "$D" --variant "$V" --features "$FEATS/$V/$D.npz" --mats "${MATS[$J]}" \
  --checkpoint "$CKPT/UniFreq-$V" --fmctta "$FMCTTA" --tid "$T" --out "$PWD/results/paper2"
