## pangram-rubrics

Natural-language descriptions of what AI-text detectors (OpenPangram RoBERTa, OpenPangram Llama-3.2-3B, Anagram-0.4B) respond to, extracted from Inkling 2 Mini rewrites generated in [adversarial-pangram](https://github.com/davidheineman/adversarial-pangram). Inkling 2 Small (Tinker) proposes and labels features; a ridge regression on the detector scores ranks them; LLM edits test them causally.

Results: https://davidheineman.github.io/pangram-rubrics

### setup

```sh
source sc/env.sh   # venv lives on /nlp/scr
uv sync --python 3.12
```

### run

```sh
# needs TINKER_API_KEY; resumable (all Tinker calls are cached)
uv run python src/run.py budget_usd=40

# GPU scoring (RoBERTa + Llama-3B), submitted as several short candidates sharing a claim pool
bash sc/submit.sh texts,texts_raw /nlp/scr/dhei/pangram-rubrics/data/pilot 4

# build the site data
uv run python .plotting/build_site.py
```

```sh
# Anagram scorer runs in its own venv (needs bf16 GPUs)
bash sc/submit_all.sh texts /nlp/scr/dhei/pangram-rubrics/data/pilot
# judge ablations, 3-detector refit, bigger causal set; Anagram-driven proposal round
uv run python src/extras.py && uv run python src/anagram_round.py
```
