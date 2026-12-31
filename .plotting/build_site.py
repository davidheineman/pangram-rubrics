import json
import random
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402
import surface  # noqa: E402

ROOT = Path("/nlp/scr/dhei/pangram-rubrics/data/v2")
OUT = Path(__file__).resolve().parents[1] / "site" / "data" / "site-data.js"
CLF = ("roberta", "llama", "anagram")
ROUNDS = ("r1", "r2", "r3")


def load(name):
    return json.loads((ROOT / name).read_text())


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def y_sd(texts, scores):
    # s.d. of each detector's within-prompt logit score on training prompts, to put coefficients on one scale
    groups = np.array([t["prompt_id"] for t in texts])
    train = np.array([t["split"] == "train" for t in texts])
    out = {}
    for c in CLF:
        y = logit([scores[t["id"]][c] for t in texts])
        for g in np.unique(groups):
            y[groups == g] -= y[groups == g].mean()
        out[c] = float(y[train].std())
    return out


def examples(texts, scores, labels, features, k=3):
    rng = random.Random(4)
    by_prompt = {}
    for t in texts:
        if t["split"] == "test":
            by_prompt.setdefault(t["prompt_id"], []).append(t)
    pairs = []
    for group in by_prompt.values():
        group = sorted(group, key=lambda t: scores[t["id"]]["roberta"])
        lo, hi = group[0], group[-1]
        if scores[hi["id"]]["roberta"] > 0.95 and scores[lo["id"]]["roberta"] < 0.2:
            pairs.append((hi, lo))
    rng.shuffle(pairs)
    names = {f["id"]: f["name"] for f in features}
    return [{"instruction": hi["instruction"], "texts": [
        {"text": t["text"], **{c: scores[t["id"]][c] for c in CLF},
         "features": [names[f] for f, v in labels[t["id"]].items() if v == 1 and f in names]} for t in (hi, lo)]}
        for hi, lo in pairs[:k]]


def evasion_examples(k=2):
    rows = data.read_jsonl(ROOT / "evasion.jsonl")
    sc = data.scores(type("C", (), {"path": ROOT})(), "evasion")
    by_row = {}
    for r in rows:
        if r["id"] in sc:
            by_row.setdefault(r["row"], {})[r["method"]] = {"text": r["text"], **{c: sc[r["id"]].get(c) for c in CLF}}
    want = ("baseline", "rewrite_rubric_style", "rewrite_rubric_full")
    keys = [row for row, v in by_row.items() if set(want) <= v.keys()]
    random.Random(1).shuffle(keys)
    instr = {r["row"]: r["instruction"] for r in rows}
    return [{"instruction": instr[row], **{m: by_row[row][m] for m in want}} for row in keys[:k]]


def main():
    texts = data.read_jsonl(ROOT / "texts.jsonl")
    scores = data.scores(type("C", (), {"path": ROOT})(), "texts")
    texts = [t for t in texts if all(scores[t["id"]].get(c) is not None for c in CLF)]
    features = [f for r in ROUNDS for f in load(f"features_{r}.json")]
    labels = load("labels_r1.json")
    for r in ROUNDS[1:]:
        for tid, extra in load(f"labels_{r}.json").items():
            labels[tid].update(extra)
    fit = load("fit.json")
    sd = y_sd(texts, scores)
    causal = load("causal.json")
    usage = data.read_jsonl(ROOT / "tinker-usage.jsonl")
    by_tag = {}
    for u in usage:
        by_tag[u["tag"]] = by_tag.get(u["tag"], 0) + u["usd"]
    quest_cost = {"train": 0.0, "eval": 0.0}
    for path in (ROOT / "quest").glob("row-*.jsonl"):
        log = data.read_jsonl(path)
        for r in log[1:]:
            u = r["usage"]
            quest_cost[log[0]["prompt"]["split"]] += (u["prefill"] * 0.15 + u["cached"] * 0.015 + u["sample"] * 0.50) / 1e6
    dpo = load("dpo/final.json") if (ROOT / "dpo" / "final.json").exists() else None
    evasion = load("evasion_summary.json") if (ROOT / "evasion_summary.json").exists() else {}
    rewrite = load("rewrite_prompts.json")
    cost = {"small_total": sum(by_tag.values()), "small_calls": len(usage), "by_tag": by_tag, "quest_mini": quest_cost,
            "dpo_train": dpo["train_usd_estimate"] if dpo else None}

    def scaled(fid):
        entry = fit["features"][fid]
        out = {"mean": entry["mean"]}
        for c in CLF:
            out[c] = {k: v / sd[c] if k != "r" else v for k, v in entry[c].items()}
        return out

    feats = []
    surface_names = [n for n, _ in surface.FEATURES]
    sample = [surface.compute(t["text"]) for t in texts[:1000]]
    for k, (name, desc) in enumerate(surface.FEATURES):
        if np.std([row[k] for row in sample]) == 0:  # e.g. "ends mid-sentence" is constant on the fixed data
            continue
        feats.append({"id": name, "name": desc, "question": desc, "kind": "surface", **scaled(name)})
    for f in features:
        feats.append({"id": f["id"], "name": f["name"], "question": f["question"], "kind": f"llm-{f['round']}", **scaled(f["id"])})
    names = {f["id"]: f["name"] for f in feats}
    coef_corr = {f"{a}_{b}": float(np.corrcoef([f[a]["coef"] for f in feats], [f[b]["coef"] for f in feats])[0, 1])
                 for a, b in combinations(CLF, 2)}
    questions = {f["id"]: f["question"] for f in feats}
    causal_rows = []
    for key, entry in causal["table"].items():
        fid, direction = key.split("/")
        causal_rows.append({"id": fid, "direction": direction, "name": names.get(fid, fid), "question": questions.get(fid, ""), **entry})
    forward = {c: [{**s, "name": names.get(s["added"], s["added"])} for s in curve] for c, curve in fit["forward"].items()}
    site = {
        "n_texts": len(texts), "n_prompts": len({t["prompt_id"] for t in texts}),
        "n_test_prompts": len({t["prompt_id"] for t in texts if t["split"] == "test"}),
        "n_eval": len(data.read_jsonl(ROOT / "evasion_base.jsonl")), "surface_names": surface_names,
        "y_sd": sd, "models": fit["models"], "baselines": fit["baselines"], "forward": forward, "reference": fit["reference"],
        "features": feats, "coef_corr": coef_corr, "judge": load("judge.json"), "causal": causal_rows,
        "causal_confirmed": causal["confirmed"], "cost": cost, "evasion": evasion,
        "rewrite": {"features": [names.get(i, i) for i in rewrite["features"]], "template": rewrite["template"],
                    "prompts": rewrite["prompts"]},
        "dpo": dpo, "examples": examples(texts, scores, labels, features),
        "evasion_examples": evasion_examples() if (ROOT / "evasion.jsonl").exists() else [],
        "n_hypotheses": {r: len(load(f"hypotheses_{r}.json")) for r in ROUNDS},
        "n_features": {r: len(load(f"features_{r}.json")) for r in ROUNDS},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.SITE_DATA = " + json.dumps(site, ensure_ascii=False) + ";\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
