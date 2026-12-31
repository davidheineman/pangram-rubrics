#!/usr/bin/env bash
# usage: sc/submit.sh <task-name> <root> [n-candidates]
# submits several short, small candidates across partitions; the claim pool dedupes work
set -euo pipefail
task=$1; root=$2; n=${3:-4}
logs=/nlp/scr/dhei/pangram-rubrics/logs
parts=(jag-standard,jag-lo sphinx,sphinx-lo,sc-loprio miso,miso-lo jag-standard,miso,sphinx,miso-lo,sphinx-lo,jag-lo,sc-loprio)
for i in $(seq 0 $((n - 1))); do
  p=${parts[$((i % ${#parts[@]}))]}
  sbatch --parsable --account=miso --partition=$p --time=00:45:00 --job-name=rubric-$task \
    --output=$logs/%x-%j.out --export=ALL /nlp/u/dhei/pangram-rubrics/sc/score.sbatch "$task" "$root"
done
