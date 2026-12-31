import json
import random
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402
import surface  # noqa: E402

ROOT = Path("/nlp/scr/dhei/pangram-rubrics/data/pilot")
OUT = Path(__file__).resolve().parents[1] / "site" / "data" / "site-data.js"
CLF = ("roberta", "llama")


def load(name):
    return json.loads((ROOT / name).read_text())


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def artifact_effects():
    raw = data.read_jsonl(ROOT / "texts_raw.jsonl")
    scores = data.scores(type("C", (), {"path": ROOT})(), "texts_raw")
    raw = [t for t in raw if t["id"] in scores]
    tags = [set(data.artifacts(t["text"])) for t in raw]
    out = []
    for name, label in (("meta", "leaked drafting notes"), ("unfinished", "ends mid-sentence"),
                        ("spacing", "spacing glitch (space before punctuation)")):
        has = np.array([name in t for t in tags])
        row = {"name": name, "label": label, "prevalence": float(has.mean()), "n": int(has.sum())}
        for c in CLF:
            s = np.array([scores[t["id"]][c] for t in raw])
            row[c] = {"with": float(s[has].mean()), "without": float(s[~has].mean())}
        out.append(row)
    clean = np.array([not t for t in tags])
    example = next(t for t, tg in zip(raw, tags) if "meta" in tg and scores[t["id"]]["roberta"] < 0.3)
    return {"rows": out, "clean_frac": float(clean.mean()), "n": len(raw),
            "example": {"text": example["text"], **{c: scores[example["id"]][c] for c in CLF}}}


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
    out = []
    for hi, lo in pairs[:k]:
        out.append({"instruction": hi["instruction"], "texts": [
            {"text": t["text"], **{c: scores[t["id"]][c] for c in CLF},
             "features": [names[f] for f, v in labels[t["id"]].items() if v == 1 and f in names]}
            for t in (hi, lo)]})
    return out


def main():
    texts = data.read_jsonl(ROOT / "texts.jsonl")
    scores = data.scores(type("C", (), {"path": ROOT})(), "texts")
    features = load("features_v1.json") + load("features_v2.json")
    labels = load("labels_v1.json")
    for tid, extra in load("labels_v2.json").items():
        labels[tid].update(extra)
    fit = load("fit_final.json")
    fit_v1 = load("fit_v1.json")
    judge = load("judge.json")
    causal = load("causal.json") if (ROOT / "causal.json").exists() else {}
    usage = data.read_jsonl(ROOT / "tinker-usage.jsonl")
    by_tag = {}
    for u in usage:
        by_tag[u["tag"]] = by_tag.get(u["tag"], 0) + u["usd"]
    cost = {"total": sum(by_tag.values()), "by_tag": by_tag, "calls": len(usage)}

    feats = []
    for name, desc in surface.FEATURES:
        if name == "unfinished":  # constant on the clean set
            continue
        feats.append({"id": name, "name": desc, "question": desc, "kind": "surface", **fit["features"][name]})
    for f in features:
        feats.append({"id": f["id"], "name": f["name"], "question": f["question"], "more_in": f["more_in"],
                      "support": f.get("support"), "kind": f"llm-r{f['round']}", **fit["features"][f["id"]]})

    causal_rows = []
    fmap = {f["id"]: f for f in feats}
    for key, entry in causal.items():
        fid, direction = key.split("/")
        causal_rows.append({"id": fid, "direction": direction, "name": fmap[fid]["name"] if fid in fmap else "control",
                            "question": fmap[fid]["question"] if fid in fmap else "", **entry})

    rob = np.array([scores[t["id"]]["roberta"] for t in texts])
    lla = np.array([scores[t["id"]]["llama"] for t in texts])
    site = {
        "n_texts": len(texts), "n_prompts": len({t["prompt_id"] for t in texts}),
        "n_test_prompts": len({t["prompt_id"] for t in texts if t["split"] == "test"}),
        "score_mean": {"roberta": float(rob.mean()), "llama": float(lla.mean())},
        "score_hist": {c: np.histogram(v, bins=20, range=(0, 1))[0].tolist() for c, v in (("roberta", rob), ("llama", lla))},
        "models": fit["models"], "models_v1": fit_v1["models"], "reference": fit["reference"],
        "features": feats, "judge": judge, "causal": causal_rows, "cost": cost,
        "artifacts": artifact_effects(), "examples": examples(texts, scores, labels, features),
        "n_hypotheses": [len(load("hypotheses_v1.json")), len(load("hypotheses_v2.json"))],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.SITE_DATA = " + json.dumps(site, ensure_ascii=False) + ";\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
