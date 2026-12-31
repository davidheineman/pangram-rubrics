#!/usr/bin/env bash
# usage: sc/submit_all.sh <task> <root>; RoBERTa+Llama and Anagram scorers, short + long candidates across partitions
task=$1; root=$2; logs=/nlp/scr/dhei/pangram-rubrics/logs
cd /nlp/u/dhei/pangram-rubrics
for script in score.sbatch score_anagram.sbatch; do
  for spec in "--account=miso --partition=jag-standard,jag-lo --time=00:45:00" "--account=miso --partition=sc-loprio --time=00:20:00" \
              "--account=nlp --partition=jag-standard,jag-lo --time=00:20:00" "--account=nlp --partition=sc-loprio,sphinx-lo,miso-lo --time=00:20:00" \
              "--account=miso --partition=jag-standard,miso,sphinx,miso-lo,sphinx-lo,jag-lo,sc-loprio --time=00:45:00"; do
    sbatch --parsable $spec --mem=14G --cpus-per-task=1 --job-name=rubric-$task --output=$logs/%x-%j.out --export=ALL sc/$script "$task" "$root"
  done
done
