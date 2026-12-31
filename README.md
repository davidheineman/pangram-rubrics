## pangram-rubrics

Natural-language descriptions of what AI-text detectors (OpenPangram RoBERTa, OpenPangram Llama-3.2-3B, Anagram-0.4B) respond to in Inkling 2 Mini answers, tested with causal edits and used to rewrite answers past the detectors.

Results: https://davidheineman.github.io/pangram-rubrics

### setup

```sh
source sc/env.sh   # venv lives on /nlp/scr
uv sync --python 3.12
# Anagram runs in its own venv (needs bf16 GPUs); see sc/score_anagram.sbatch
```

### run

```sh
R=/nlp/scr/dhei/pangram-rubrics/data/v2
# 1. QUEST search with the fixed generator (GPU jobs, resumable claim pool)
sbatch sc/quest.sbatch 96
# 2. DPO on the search pairs (Tinker)
uv run python src/dpo.py
# 3. features, regression, judge ablations, causal edits, rubric rewrites, evasion table
#    (submits GPU scoring jobs via sc/submit_all.sh; every Tinker call is cached)
uv run python src/pipeline.py root=$R budget_usd=60
# 4. site data
uv run python .plotting/build_site.py
```
