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
CLF = ("roberta", "llama", "anagram")


def load(name):
    return json.loads((ROOT / name).read_text())


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def artifact_effects():
    raw = data.read_jsonl(ROOT / "texts_raw.jsonl")
    scores = data.scores(type("C", (), {"path": ROOT})(), "texts_raw")
    raw = [t for t in raw if t["id"] in scores and all(scores[t["id"]].get(c) is not None for c in CLF)]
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


def main():
    texts = data.read_jsonl(ROOT / "texts.jsonl")
    scores = data.scores(type("C", (), {"path": ROOT})(), "texts")
    rounds = [r for r in (1, 2, 3) if (ROOT / f"features_v{r}.json").exists()]
    features = [f for r in rounds for f in load(f"features_v{r}.json")]
    labels = load("labels_v1.json")
    for r in rounds[1:]:
        for tid, extra in load(f"labels_v{r}.json").items():
            labels[tid].update(extra)
    fit = load("fit_v4.json") if 3 in rounds else load("fit_v3.json")
    fit_main = load("fit_v3.json")
    sd = y_sd(texts, scores)
    judge = load("judge_v2.json")
    causal = load("causal_v2.json") if (ROOT / "causal_v2.json").exists() else {}
    usage = data.read_jsonl(ROOT / "tinker-usage.jsonl")
    by_tag = {}
    for u in usage:
        by_tag[u["tag"]] = by_tag.get(u["tag"], 0) + u["usd"]
    cost = {"total": sum(by_tag.values()), "by_tag": by_tag, "calls": len(usage)}

    def scaled(fid):
        entry = fit["features"][fid]
        out = {"mean": entry["mean"]}
        for c in CLF:
            out[c] = {k: v / sd[c] if k != "r" else v for k, v in entry[c].items()}
        return out

    feats = []
    for name, desc in surface.FEATURES:
        if name == "unfinished":  # constant on the clean set
            continue
        feats.append({"id": name, "name": desc, "question": desc, "kind": "surface", **scaled(name)})
    for f in features:
        feats.append({"id": f["id"], "name": f["name"], "question": f["question"], "more_in": f["more_in"],
                      "support": f.get("support"), "kind": f"llm-r{f['round']}", **scaled(f["id"])})
    coef_corr = {}
    for a, b in combinations(CLF, 2):
        coef_corr[f"{a}_{b}"] = float(np.corrcoef([f[a]["coef"] for f in feats], [f[b]["coef"] for f in feats])[0, 1])

    causal_rows = []
    fmap = {f["id"]: f for f in feats}
    for key, entry in causal.items():
        fid, direction = key.split("/")
        causal_rows.append({"id": fid, "direction": direction, "name": fmap[fid]["name"] if fid in fmap else fid,
                            "question": fmap[fid]["question"] if fid in fmap else "", **entry})

    confirmed = {}
    for c in CLF:
        ids = sorted({k.split("/")[0] for k in causal if k.split("/")[1] in ("add", "remove")})
        confirmed[c] = [i for i in ids if (causal[i + "/add"][c]["lo"] > 0 and causal[i + "/remove"][c]["hi"] < 0)
                        or (causal[i + "/add"][c]["hi"] < 0 and causal[i + "/remove"][c]["lo"] > 0)]
    site = {
        "causal_confirmed": confirmed, "n_causal_features": len({k.split("/")[0] for k in causal if k.split("/")[1] in ("add", "remove")}),
        "n_texts": len(texts), "n_prompts": len({t["prompt_id"] for t in texts}),
        "n_test_prompts": len({t["prompt_id"] for t in texts if t["split"] == "test"}),
        "y_sd": sd, "models": fit["models"], "models_v3": fit_main["models"], "reference": fit["reference"],
        "features": feats, "coef_corr": coef_corr, "judge": judge, "causal": causal_rows, "cost": cost,
        "artifacts": artifact_effects(), "examples": examples(texts, scores, labels, features),
        "n_hypotheses": [len(load(f"hypotheses_v{r}.json")) for r in rounds],
        "n_features": {f"r{r}": len(load(f"features_v{r}.json")) for r in rounds},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.SITE_DATA = " + json.dumps(site, ensure_ascii=False) + ";\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
