#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --constraint=ampere|ada|hopper|blackwell|turing
source /nlp/u/dhei/pangram-rubrics/sc/env.sh
cd /nlp/u/dhei/pangram-rubrics
echo "[$(date -Is)] job=$SLURM_JOB_ID host=$(hostname) partition=$SLURM_JOB_PARTITION task=$1"
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] && unset CUDA_VISIBLE_DEVICES
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec uv run --no-sync python src/score.py "$1" "$2"
