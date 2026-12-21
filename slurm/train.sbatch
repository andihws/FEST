#!/bin/bash
# sbatch --export=ALL,CONFIG=configs/fest_magma.yaml -J fest_magma slurm/train.sbatch
# resume after a time-out: add ,ARGS=--resume
# overrides: ,ARGS="--set k=v ..." (no commas)
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x_%j.out
module load miniforge; eval "$(conda shell.bash hook)"; conda activate flare
cd ~/CS166/FEST
export PYTHONUNBUFFERED=1
python scripts/train.py --config "$CONFIG" $ARGS
