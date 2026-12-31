import json

import numpy as np

import data
from analysis import save
from config import load

FILES = ("evasion", "evasion_extra", "evasion_dpo", "evasion_questr", "evasion_rubric")


def cost(u):
    return (u["prefill"] * 0.15 + u["cached"] * 0.015 + u["sample"] * 0.50) / 1e6


def main():
    # one summary over every evasion file: cost per output, pass rates for each detector, quality
    cfg = load()
    root = cfg.path
    rows, scores = [], {}
    for name in FILES:
        if (root / f"{name}.jsonl").exists():
            rows += data.read_jsonl(root / f"{name}.jsonl")
            scores.update(data.scores(cfg, name))
    out = {}
    for m in sorted({r["method"] for r in rows}):
        g = [r for r in rows if r["method"] == m and r["id"] in scores]
        if not g:
            continue
        entry = {"n": len(g), "usd_per_output": float(np.mean([cost(r["usage"]) + r.get("extra_usd", 0.0) for r in g])),
                 "quality": float(np.mean([r["quality"] for r in g if r.get("quality") is not None]))}
        for c, key in (("llama", "llama"), ("anagram", "anagram_share")):
            s = np.array([scores[r["id"]][key] for r in g if scores[r["id"]].get(key) is not None])
            entry[c] = {"flagged": float((s > 0.5).mean()), "mean": float(s.mean())}
        out[m] = entry
        print(f"{m:22s} n={entry['n']:3d} ${1000 * entry['usd_per_output']:6.2f}/1K q={entry['quality']:.1f} "
              f"pass OP {1 - entry['llama']['flagged']:.0%} AN {1 - entry['anagram']['flagged']:.0%}")
    save(root / "evasion_summary.json", out)


if __name__ == "__main__":
    main()
