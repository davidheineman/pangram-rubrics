#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --constraint=ampere|ada|hopper
#SBATCH --exclude=viscam14,jagupard31
source /nlp/u/dhei/pangram-rubrics/sc/env.sh
cd /nlp/u/dhei/pangram-rubrics
echo "[$(date -Is)] job=$SLURM_JOB_ID host=$(hostname) partition=$SLURM_JOB_PARTITION task=$1"
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] && unset CUDA_VISIBLE_DEVICES
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec /nlp/scr/dhei/pangram-rubrics/ext/venv-anagram08/bin/python src/score_anagram.py "$1" "$2"
