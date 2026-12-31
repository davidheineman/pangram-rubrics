#!/usr/bin/env bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --constraint=ampere|ada|hopper|turing
source /nlp/u/dhei/pangram-rubrics/sc/env.sh
cd /nlp/u/dhei/pangram-rubrics
echo "[$(date -Is)] job=$SLURM_JOB_ID host=$(hostname) partition=$SLURM_JOB_PARTITION"
[ -z "${CUDA_VISIBLE_DEVICES:-}" ] && unset CUDA_VISIBLE_DEVICES
exec uv run --no-sync python src/quest.py /nlp/scr/dhei/pangram-rubrics/data/v2/prompts.json /nlp/scr/dhei/pangram-rubrics/data/v2/quest ${1:-48}
