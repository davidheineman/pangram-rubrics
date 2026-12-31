import json
import random
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402
import surface  # noqa: E402

ROOT = Path("/nlp/scr/dhei/pangram-rubrics/data/v3")
OUT = Path(__file__).resolve().parents[1] / "site" / "data" / "site-data.js"
CLF = ("llama", "anagram")
TARGET = "llama"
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
        group = sorted(group, key=lambda t: scores[t["id"]][TARGET])
        lo, hi = group[0], group[-1]
        if scores[hi["id"]][TARGET] > 0.95 and scores[lo["id"]][TARGET] < 0.3:
            pairs.append((hi, lo))
    rng.shuffle(pairs)
    names = {f["id"]: f["name"] for f in features}
    return [{"instruction": hi["instruction"], "texts": [
        {"text": t["text"], **{c: scores[t["id"]][c] for c in CLF}} for t in (hi, lo)]}
        for hi, lo in pairs[:k]]


def evasion_examples(k=2):
    rows = data.read_jsonl(ROOT / "evasion.jsonl") + data.read_jsonl(ROOT / "evasion_extra.jsonl")
    C = type("C", (), {"path": ROOT})()
    sc = {**data.scores(C, "evasion"), **data.scores(C, "evasion_extra")}
    by_row = {}
    for r in rows:
        if r["id"] in sc:
            by_row.setdefault(r["row"], {})[r["method"]] = {"text": r["text"], **{c: sc[r["id"]].get(c) for c in CLF}}
    want = ("baseline", "rewrite_rubric_small", "rewrite_edits_small")
    keys = [row for row, v in by_row.items() if set(want) <= v.keys()]
    random.Random(1).shuffle(keys)
    instr = {r["row"]: r["instruction"] for r in rows}
    return [{"instruction": instr[row], **{m: by_row[row][m] for m in want}} for row in keys[:k]]


def score_gaps(texts, scores, features, labels, boots=300):
    # interpretable effect size: within-prompt score difference (points out of 100) between answers that have a feature and
    # answers to the same prompt that don't; for continuous features, the top vs bottom third (after removing prompt means)
    groups = np.array([t["prompt_id"] for t in texts])
    prompts, gi = np.unique(groups, return_inverse=True)
    names = [n for n, _ in surface.FEATURES]
    S = np.array([surface.compute(t["text"]) for t in texts])
    cols = {n: S[:, k] for k, n in enumerate(names)}
    for f in features:
        cols[f["id"]] = np.array([labels[t["id"]].get(f["id"], np.nan) for t in texts], dtype=float)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(prompts), (boots, len(prompts)))
    out = {}
    for c in CLF:
        y = np.array([scores[t["id"]][c] for t in texts]) * 100
        y = y - (np.bincount(gi, y) / np.bincount(gi))[gi]
        for fid, x in cols.items():
            ok = ~np.isnan(x)
            if np.nanstd(x) == 0:
                continue
            if set(np.unique(x[ok])) <= {0.0, 1.0}:
                hi, lo = ok & (x == 1), ok & (x == 0)
            else:
                xd = x - (np.bincount(gi, x) / np.bincount(gi))[gi]
                q1, q2 = np.quantile(xd, [1 / 3, 2 / 3])
                hi, lo = xd >= q2, xd <= q1
            sh, nh = np.bincount(gi, y * hi, len(prompts)), np.bincount(gi, hi.astype(float), len(prompts))
            sl, nl = np.bincount(gi, y * lo, len(prompts)), np.bincount(gi, lo.astype(float), len(prompts))
            gap = sh.sum() / max(nh.sum(), 1) - sl.sum() / max(nl.sum(), 1)
            b = sh[draws].sum(1) / np.maximum(nh[draws].sum(1), 1) - sl[draws].sum(1) / np.maximum(nl[draws].sum(1), 1)
            out.setdefault(fid, {})[c] = {"gap": float(gap), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}
    return out


def word_length_curve(texts, scores, bins=8):
    # within-prompt: subtract each prompt's mean word length and mean logit score, then bin by word length
    k = [n for n, _ in surface.FEATURES].index("word_len")
    groups = np.array([t["prompt_id"] for t in texts])
    wl = np.array([surface.compute(t["text"])[k] for t in texts])
    out = {}
    for g in np.unique(groups):
        wl[groups == g] -= wl[groups == g].mean()
    edges = np.quantile(wl, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, wl, side="right") - 1, 0, bins - 1)
    for c in CLF:
        y = logit([scores[t["id"]][c] for t in texts])
        for g in np.unique(groups):
            y[groups == g] -= y[groups == g].mean()
        pts = []
        for b in range(bins):
            m = which == b
            se = y[m].std() / np.sqrt(m.sum())
            pts.append({"x": float(wl[m].mean()), "y": float(y[m].mean()), "lo": float(y[m].mean() - 1.96 * se),
                        "hi": float(y[m].mean() + 1.96 * se), "n": int(m.sum())})
        out[c] = pts
    return out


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
    gaps = score_gaps(texts, scores, features, labels)
    for f in feats:
        f["gap"] = gaps.get(f["id"], {c: {"gap": 0.0, "lo": 0.0, "hi": 0.0} for c in CLF})
    names = {f["id"]: f["name"] for f in feats}
    coef_corr = {f"{a}_{b}": float(np.corrcoef([f[a]["coef"] for f in feats], [f[b]["coef"] for f in feats])[0, 1])
                 for a, b in combinations(CLF, 2)}
    questions = {f["id"]: f["question"] for f in feats}
    causal_rows = []
    for key, entry in causal["table"].items():
        fid, direction = key.split("/")
        causal_rows.append({"id": fid, "direction": direction, "name": names.get(fid, fid), "question": questions.get(fid, ""), **entry})
    forward = {c: [{**s, "name": names.get(s["added"], s["added"])} for s in curve] for c, curve in fit["forward"].items()}
    full = load("forward_full.json") if (ROOT / "forward_full.json").exists() else fit["forward"]
    forward_full = {c: [{**s, "name": names.get(s["added"], s["added"])} for s in curve] for c, curve in full.items()}
    site = {
        "n_texts": len(texts), "n_prompts": len({t["prompt_id"] for t in texts}),
        "n_test_prompts": len({t["prompt_id"] for t in texts if t["split"] == "test"}),
        "n_eval": len(data.read_jsonl(ROOT / "evasion_base.jsonl")), "surface_names": surface_names,
        "y_sd": sd, "models": fit["models"], "baselines": fit["baselines"], "forward": forward, "forward_full": forward_full, "reference": fit["reference"],
        "features": feats, "coef_corr": coef_corr, "judge": load("judge.json"), "causal": causal_rows,
        "causal_confirmed": causal["confirmed"], "cost": cost, "evasion": evasion,
        "rewrite": {"features": [names.get(i, i) for i in rewrite["features"]], "template": rewrite["template"],
                    "prompts": rewrite["prompts"]},
        "dpo": dpo, "examples": examples(texts, scores, labels, features),
        "evasion_examples": evasion_examples() if (ROOT / "evasion.jsonl").exists() else [],
        "word_length": word_length_curve(texts, scores),
        "n_hypotheses": {r: len(load(f"hypotheses_{r}.json")) for r in ROUNDS},
        "n_features": {r: len(load(f"features_{r}.json")) for r in ROUNDS},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.SITE_DATA = " + json.dumps(site, ensure_ascii=False) + ";\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
