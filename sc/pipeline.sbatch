#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
# CPU-only driver for the Tinker pipeline (it submits its own GPU scoring jobs)
source /nlp/u/dhei/pangram-rubrics/sc/env.sh
cd /nlp/u/dhei/pangram-rubrics
echo "[$(date -Is)] job=$SLURM_JOB_ID host=$(hostname)"
exec uv run --no-sync python src/pipeline.py root=/nlp/scr/dhei/pangram-rubrics/data/v3 budget_usd=60 propose_gap=0.3
