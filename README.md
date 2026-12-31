## pangram-rubrics

Natural-language descriptions of what two AI-text detectors (OpenPangram = pangram/editlens_Llama-3.2-3B, and Anagram-0.8B) respond to in Inkling 2 Mini answers, tested with causal edits and used to rewrite answers past the detectors.

Results: https://davidheineman.github.io/pangram-rubrics

### setup

```sh
source sc/env.sh   # venv lives on /nlp/scr
uv sync --python 3.12
# Anagram runs in its own venv (needs bf16 GPUs); see sc/score_anagram.sbatch
```

### run

```sh
R=/nlp/scr/dhei/pangram-rubrics/data/v3
# 1. QUEST search with the fixed generator (GPU jobs, resumable claim pool)
sbatch sc/quest.sbatch 96
# 2. DPO on the search pairs (Tinker)
uv run python src/dpo.py
# 3. (CPU driver job: sbatch sc/pipeline.sbatch) features, regression, judge ablations, causal edits, rubric rewrites, evasion table
#    (submits GPU scoring jobs via sc/submit_all.sh; every Tinker call is cached)
uv run python src/pipeline.py root=$R budget_usd=60
# 4. stronger rubric rewrites with Inkling 2 Small, then site data
uv run python src/rewrite_small.py root=$R
uv run python .plotting/build_site.py
```
