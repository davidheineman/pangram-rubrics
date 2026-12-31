#!/usr/bin/env bash
# usage: sc/pin.sh <task> <root>; submit short scoring jobs pinned to nodes with idle Ampere-or-newer GPUs
task=$1; root=$2; cd /nlp/u/dhei/pangram-rubrics
nodes=$(sinfo -N -h -O NodeList:16,Partition:14,Gres:34,GresUsed:44,StateCompact:8 -p jag-standard,jag-lo,sphinx,sphinx-lo,sc-loprio \
  | awk '{split($3,a,":");split($4,b,":"); if (a[3]+0 > b[3]+0 && $5 !~ /drain|down/) print $1":"$3}' | sort -u \
  | grep -E "a100|h100|h200|l40s|a6000|a5000|a40|rtx6000ada" | grep -vE "jagupard31|viscam14" | cut -d: -f1 | head -4)
i=0
for n in $nodes; do
  acct=miso; (( i % 2 )) && acct=nlp
  part=sc-loprio; [[ $n == jagupard* ]] && part=jag-standard,jag-lo
  for script in score.sbatch score_anagram.sbatch; do
    sbatch --parsable --account=$acct --partition=$part --nodelist=$n --time=00:20:00 --mem=14G --cpus-per-task=1 \
      --job-name=rubric-$task --output=/nlp/scr/dhei/pangram-rubrics/logs/%x-%j.out --export=ALL sc/$script "$task" "$root"
  done
  i=$((i+1))
done
echo "pinned to: $nodes"
