#!/usr/bin/env bash
# wait until every prompt's QUEST log is complete, then launch DPO and the rubric pipeline (both resumable)
source /nlp/u/dhei/pangram-rubrics/sc/env.sh
cd /nlp/u/dhei/pangram-rubrics
R=/nlp/scr/dhei/pangram-rubrics/data/v3
L=/nlp/scr/dhei/pangram-rubrics/logs
until uv run --no-sync python - <<'PY'
import json, sys
from pathlib import Path
R = Path("/nlp/scr/dhei/pangram-rubrics/data/v3")
P = json.loads((R / "prompts.json").read_text())
need = {"train": 50, "eval": 100}
left = 0
for p in P:
    f = R / "quest" / f"row-{p['row']}.jsonl"
    t = f.read_text() if f.exists() else ""
    s, k = t.count('"event": "scored"'), t.count('"event": "skipped"')
    left += not (s >= need[p["split"]] or s + k >= 250)
print(f"{left} prompts left", flush=True)
sys.exit(1 if left else 0)
PY
do sleep 120; done
echo "[$(date -Is)] quest complete; launching DPO and pipeline"
setsid nohup uv run --no-sync python src/dpo.py root=$R > $L/dpo3.log 2>&1 < /dev/null &
setsid nohup uv run --no-sync python src/pipeline.py root=$R budget_usd=60 > $L/pipeline3.log 2>&1 < /dev/null &

