import glob
import json
import re
import random
from pathlib import Path

import numpy as np


def read_jsonl(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


ARTIFACTS = {
    # drafting notes or offers that leak into the visible answer (case-sensitive where the trigger word is common prose)
    "meta": re.compile(r"(?:^|[.!?]\s+)Need\b|\b\d{2,3}(?:[–-]\d{2,3})? words\b|\bword count\b|\bcount(?:ed)? (?:carefully|approx)"
                       r"|\(\d+\)|\btotal \d+\b|\b(?:Check|Ensure|Final(?: target| answer)?)\b[: ]+(?:no|only|answer|paragraph|one|\d+)\b"
                       r"|\b(?:shorter|longer|different) version\b|\bI can (?:do that|make it|shorten|expand|adjust)"),
    "spacing": re.compile(r"\w [,.;:!?]"),
}


def artifacts(text):
    found = [name for name, pattern in ARTIFACTS.items() if pattern.search(text)]
    if not text.rstrip().endswith((".", "!", "?", '"', "”", ")")):
        found.append("unfinished")
    return found


def load_prompts(patterns: list):
    prompts = {}
    for pattern in patterns:
        for file in sorted(glob.glob(pattern)):
            rows = read_jsonl(Path(file))
            config = rows[0]
            instruction = config["prompt"]["instruction"]
            if config["prompt"].get("input"):
                instruction += "\nInput: " + config["prompt"]["input"]
            if instruction in prompts:
                continue
            seen, texts = set(), []
            for row in rows:
                if row.get("event") == "scored" and row["text"] not in seen and "score" in row["result"]:
                    seen.add(row["text"])
                    texts.append((row["text"], row["result"]["score"]))
            prompts[instruction] = texts
    return prompts


def spread(texts: list, k: int):
    # choose k texts whose scores cover the prompt's score range evenly
    texts = sorted(texts, key=lambda t: t[1])
    scores = np.array([t[1] for t in texts])
    chosen = []
    for target in np.linspace(scores[0], scores[-1], k):
        order = np.argsort(np.abs(scores - target))
        for i in order:
            if i not in chosen:
                chosen.append(int(i))
                break
    return [texts[i] for i in sorted(chosen)]


def build(cfg):
    out = cfg.path / "texts.jsonl"
    if out.exists():
        return read_jsonl(out)
    prompts = load_prompts(cfg.sources)
    prompts = {p: [t for t in texts if not artifacts(t[0])] for p, texts in prompts.items()}
    eligible = sorted(p for p, t in prompts.items() if len(t) >= 3 * cfg.texts_per_prompt)
    rng = random.Random(cfg.seed)
    chosen = rng.sample(eligible, cfg.prompts)
    test = set(chosen[:cfg.test_prompts])
    rows = []
    for pid, instruction in enumerate(chosen):
        for j, (text, score) in enumerate(spread(prompts[instruction], cfg.texts_per_prompt)):
            rows.append({"id": f"p{pid:03d}-t{j}", "prompt_id": pid, "instruction": instruction,
                         "split": "test" if instruction in test else "train", "text": text,
                         "roberta_orig": score})
    write_jsonl(out, rows)
    print(f"{len(prompts)} prompts, {len(eligible)} eligible, wrote {len(rows)} texts to {out}")
    return rows


def scores(cfg, name="texts"):
    # GPU-scored outputs: {id: {"roberta": s, "llama": s}}
    result = {}
    for file in sorted((cfg.path / f"scores-{name}").glob("shard-*.jsonl")):
        for row in read_jsonl(file):
            result[row["id"]] = row
    for file in sorted((cfg.path / f"scores-anagram-{name}").glob("shard-*.jsonl")):
        for row in read_jsonl(file):
            result.setdefault(row["id"], {}).update(row)
    return result
