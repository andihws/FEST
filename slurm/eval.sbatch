#!/bin/bash
# sbatch --export=ALL,CONFIG=configs/fest_magma.yaml[,CKPT=last] -J eval slurm/eval.sbatch
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -t 16:00:00
#SBATCH -o logs/%x_%j.out
module load miniforge; eval "$(conda shell.bash hook)"; conda activate flare
cd ~/CS166/FEST
export PYTHONUNBUFFERED=1
CKPT=${CKPT:-best}
EXP=$(python -c "from fest.config import load_config, experiment_dir; print(experiment_dir(load_config('$CONFIG')))")
TEST_NAME=$(python -c "from fest.config import load_config; print(load_config('$EXP/config.yaml')['test_name'])")
case "$CKPT" in best|last) TAG=$CKPT ;; *) TAG=ckpt ;; esac
# small caches: store reads are fast
python scripts/test.py --config "$EXP/config.yaml" --ckpt "$CKPT" \
  --set frag_cache_size=5000 graph_cache_size=20000 || exit 1
python scripts/evaluate.py "$EXP/result_${TAG}_${TEST_NAME}.pkl" --ci --mces --mces_processes 10
