#!/usr/bin/env bash
# emit new important lines from all pilot logs (pipeline + every slurm job), polling
cd /nlp/scr/dhei/pangram-rubrics/logs
declare -A seen
while true; do
  for f in pilot.log rubric-*.out; do
    [ -f "$f" ] || continue
    n=$(grep -cE "models loaded|shard [0-9]+ done|exiting|Traceback|Error|Killed|OOM|fit:|hypotheses ->|labels v|judge:|edits written|done;|BudgetExceeded|call failed|CANCELLED|DUE TO TIME" "$f")
    old=${seen[$f]:-0}
    if (( n > old )); then
      grep -E "models loaded|shard [0-9]+ done|exiting|Traceback|Error|Killed|OOM|fit:|hypotheses ->|labels v|judge:|edits written|done;|BudgetExceeded|call failed|CANCELLED|DUE TO TIME" "$f" | tail -n $((n - old)) | sed "s|^|${f%%.out}: |" | cut -c1-300
      seen[$f]=$n
    fi
  done
  pgrep -f "python src/run.py" >/dev/null || { echo "pipeline process not running"; sleep 600; }
  sleep 20
done
