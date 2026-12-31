import json
import random
import subprocess
import time
from itertools import combinations

import numpy as np
from rich.console import Console
from sklearn.linear_model import RidgeCV

import data
import steps
import surface
from config import load
from tinker_client import Client

console = Console()
CLASSIFIERS = ("roberta", "llama", "anagram")


def say(msg):
    console.print(f"[bold cyan][{time.strftime('%X')}][/bold cyan] {msg}")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False))


def load_json(path):
    return json.loads(path.read_text())


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def wait_for_scores(cfg, name, n):
    shards = (n + 249) // 250
    while True:
        done = min(len(list((cfg.path / f"scores-{d}").glob("shard-*.jsonl"))) for d in (name, f"anagram-{name}"))
        if done >= shards:
            return data.scores(cfg, name)
        say(f"waiting for GPU scores: {name} {done}/{shards} shards")
        time.sleep(120)


def within_pairs(texts, key, gap, split):
    by_prompt = {}
    for t in texts:
        if t["split"] == split:
            by_prompt.setdefault(t["prompt_id"], []).append(t)
    pairs = []
    for group in by_prompt.values():
        for a, b in combinations(group, 2):
            if abs(a[key] - b[key]) >= gap:
                pairs.append((a, b) if a[key] > b[key] else (b, a))
    return pairs


def proposal_batches(cfg, texts, seed):
    rng = random.Random(seed)
    by_prompt = {}
    for t in texts:
        if t["split"] == "train":
            by_prompt.setdefault(t["prompt_id"], []).append(t)
    pairs = []
    for group in by_prompt.values():
        group = sorted(group, key=lambda t: t["score"])
        if group[-1]["score"] - group[0]["score"] >= cfg.propose_gap:
            pairs.append((group[-1], group[0]))
    rng.shuffle(pairs)
    n = cfg.pairs_per_batch
    return [pairs[i * n:(i + 1) * n] for i in range(cfg.propose_batches) if len(pairs) >= (i + 1) * n]


def design(texts, features, labels):
    s = np.array([surface.compute(t["text"]) for t in texts])
    l = np.array([[labels.get(t["id"], {}).get(f["id"], np.nan) for f in features] for t in texts], dtype=float)
    col_mean = np.nanmean(l, axis=0)
    l = np.where(np.isnan(l), col_mean, l)
    return s, l


def demean(x, groups):
    x = x.astype(float).copy()
    for g in np.unique(groups):
        m = groups == g
        x[m] -= x[m].mean(axis=0)
    return x


def pair_acc(pred, y, groups, raw, gap=0.1):
    hits = total = 0
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        for i, j in combinations(idx, 2):
            if abs(raw[i] - raw[j]) >= gap:
                total += 1
                hits += np.sign(pred[i] - pred[j]) == np.sign(y[i] - y[j])
    return float(hits / max(1, total)), int(total)


def fit(texts, scores, features, labels):
    s, l = design(texts, features, labels)
    groups = np.array([t["prompt_id"] for t in texts])
    train = np.array([t["split"] == "train" for t in texts])
    names = [n for n, _ in surface.FEATURES] + [f["id"] for f in features]
    keep = [k for k, (n, _) in enumerate(surface.FEATURES) if n != "word_len"]
    sets = {"surface": s, "llm": l, "both": np.hstack([s, l]), "no_wordlen": np.hstack([s[:, keep], l])}
    out = {"models": {}, "features": {}}
    for clf in CLASSIFIERS:
        raw = np.array([scores[t["id"]][clf] for t in texts])
        y = demean(logit(raw), groups)
        for name, x in sets.items():
            x = demean(x, groups)
            sd = x[train].std(axis=0)
            sd[sd == 0] = 1
            x = x / sd
            model = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(x[train], y[train])
            pred = model.predict(x)
            test = ~train
            r2 = 1 - ((y[test] - pred[test]) ** 2).sum() / (y[test] ** 2).sum()
            acc, n = pair_acc(pred[test], y[test], groups[test], raw[test])
            out["models"][f"{clf}/{name}"] = {"r2": float(r2), "pair_acc": acc, "pairs": n,
                                              "alpha": float(model.alpha_)}
            if name == "both":
                rng = np.random.default_rng(0)
                prompts = np.unique(groups[train])
                boots = []
                for _ in range(200):
                    pick = rng.choice(prompts, len(prompts))
                    idx = np.concatenate([np.where(groups == p)[0] for p in pick])
                    boots.append(RidgeCV(alphas=[model.alpha_]).fit(x[idx], y[idx]).coef_)
                boots = np.array(boots)
                for k, fname in enumerate(names):
                    xk = x[train][:, k]
                    r = float(np.corrcoef(xk, y[train])[0, 1]) if xk.std() > 0 else 0.0
                    out["features"].setdefault(fname, {})[clf] = {
                        "coef": float(model.coef_[k]), "lo": float(np.percentile(boots[:, k], 2.5)),
                        "hi": float(np.percentile(boots[:, k], 97.5)), "r": r}
    for k, fname in enumerate(names):
        col = np.hstack([s, l])[:, k]
        out["features"][fname]["mean"] = float(col.mean())
    ref = {}
    test = ~train
    raw = {c: np.array([scores[t["id"]][c] for t in texts]) for c in CLASSIFIERS}
    for a in CLASSIFIERS:
        for b in CLASSIFIERS:
            if a != b:
                ref[f"{a}_predicts_{b}"] = pair_acc(logit(raw[a])[test], logit(raw[b])[test], groups[test], raw[b][test])[0]
        for b in CLASSIFIERS:
            ref[f"pearson_{a}_{b}"] = float(np.corrcoef(demean(logit(raw[a]), groups), demean(logit(raw[b]), groups))[0, 1])
    out["reference"] = ref
    return out


def residual_batches(cfg, texts, scores, features, labels):
    s, l = design(texts, features, labels)
    groups = np.array([t["prompt_id"] for t in texts])
    x = demean(np.hstack([s, l]), groups)
    sd = x.std(axis=0)
    sd[sd == 0] = 1
    x /= sd
    raw = np.array([scores[t["id"]]["roberta"] for t in texts])
    y = demean(logit(raw), groups)
    train = np.array([t["split"] == "train" for t in texts])
    pred = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(x[train], y[train]).predict(x)
    misses = []
    for g in np.unique(groups[train]):
        idx = np.where(groups == g)[0]
        for a, b in combinations(idx, 2):
            i, j = (a, b) if raw[a] > raw[b] else (b, a)
            if raw[i] - raw[j] >= cfg.residual_gap and pred[i] <= pred[j]:
                misses.append((pred[j] - pred[i] + raw[i] - raw[j], i, j))
    misses.sort(reverse=True)
    seen, pairs = set(), []
    for _, i, j in misses:
        if groups[i] not in seen:
            seen.add(groups[i])
            a = {**texts[i], "score": raw[i]}
            b = {**texts[j], "score": raw[j]}
            pairs.append((a, b))
    n = cfg.pairs_per_batch
    return [pairs[k * n:(k + 1) * n] for k in range(cfg.residual_batches) if len(pairs) >= (k + 1) * n]


def describe(fname, features):
    for name, desc in surface.FEATURES:
        if name == fname:
            return desc
    for f in features:
        if f["id"] == fname:
            return f["question"]
    return fname


def main():
    cfg = load()
    root = cfg.path
    client = Client(root, cfg.budget_usd, cfg.workers)
    say(f"Tinker spend so far: ${client.spent:.2f} (budget ${cfg.budget_usd:.0f})")

    texts = data.build(cfg)
    for t in texts:
        t["score"] = t["roberta_orig"]
    if not (root / "scores-texts").exists() or not list((root / "scores-texts").glob("*.jsonl")):
        say("texts ready; submit GPU scoring with: sc/submit.sh texts " + str(root))

    # 1. propose features from high-gap pairs (RoBERTa scores from the original runs)
    if not (root / "features_v1.json").exists():
        batches = proposal_batches(cfg, texts, cfg.seed)
        hyps = steps.propose(client, batches, "propose-v1")
        save(root / "hypotheses_v1.json", hyps)
        merged = steps.dedupe(client, hyps, cfg.max_features, "dedupe-v1")
        for i, f in enumerate(merged):
            f["id"] = f"f{i:02d}"
            f["round"] = 1
        save(root / "features_v1.json", merged)
        say(f"{len(hyps)} hypotheses -> {len(merged)} features")
    features = load_json(root / "features_v1.json")

    # 2. label every text with every feature
    if not (root / "labels_v1.json").exists():
        save(root / "labels_v1.json", steps.label(client, texts, features, cfg.label_chunk, "label-v1"))
    labels = load_json(root / "labels_v1.json")
    say(f"labels v1 done; spend ${client.spent:.2f}")

    scores = wait_for_scores(cfg, "texts", len(texts))
    if cfg.step == "label":
        return
    save(root / "fit_v1.json", fit(texts, scores, features, labels))

    # 3. one residual round: propose features for pairs the regression gets wrong
    if not (root / "features_v2.json").exists():
        batches = residual_batches(cfg, texts, scores, features, labels)
        if not batches:
            raise RuntimeError("no residual pairs found")
        say(f"residual round: {len(batches)} batches of {cfg.pairs_per_batch} mispredicted pairs")
        extra = ("These pairs are ones our current feature list fails to explain. Our list already includes: "
                 + "; ".join(f["name"] for f in features) + ". Focus on properties NOT in that list. ")
        hyps = steps.propose(client, batches, "propose-v2", extra)
        save(root / "hypotheses_v2.json", hyps)
        merged = steps.dedupe(client, hyps, cfg.residual_new_features, "dedupe-v2", exclude=features)
        for i, f in enumerate(merged):
            f["id"] = f"g{i:02d}"
            f["round"] = 2
        save(root / "features_v2.json", merged)
    new = load_json(root / "features_v2.json")
    if not (root / "labels_v2.json").exists():
        save(root / "labels_v2.json", steps.label(client, texts, new, cfg.label_chunk, "label-v2"))
    for tid, extra_labels in load_json(root / "labels_v2.json").items():
        labels[tid].update(extra_labels)
    features = features + new
    result = fit(texts, scores, features, labels)
    save(root / "fit_final.json", result)
    say("fit: " + ", ".join(f"{k} R²={v['r2']:.2f} acc={v['pair_acc']:.2f}" for k, v in result["models"].items()))

    # 4. Argo-style check: does a rubric from the top features help an LLM judge?
    if not (root / "judge.json").exists():
        for t in texts:
            t["roberta"] = scores[t["id"]]["roberta"]
            t["llama"] = scores[t["id"]]["llama"]
        pairs = within_pairs(texts, "roberta", cfg.judge_gap, "test")
        random.Random(cfg.seed).shuffle(pairs)
        pairs = pairs[:cfg.judge_pairs]
        ranked = sorted(result["features"], key=lambda f: -abs(result["features"][f]["roberta"]["coef"]))
        top = ranked[:cfg.rubric_features]
        ai = [describe(f, features) for f in top if result["features"][f]["roberta"]["coef"] > 0]
        human = [describe(f, features) for f in top if result["features"][f]["roberta"]["coef"] < 0]
        rubric = ("\nThe detector's behavior is summarized by this rubric.\nMore AI-like:\n"
                  + "\n".join(f"- {d}" for d in ai) + "\nMore human-like:\n" + "\n".join(f"- {d}" for d in human) + "\n")
        out = {"pairs": len(pairs), "rubric_text": rubric, "rubric_features": top}
        for cond, block in (("no_rubric", ""), ("rubric", rubric)):  # noqa
            picks = steps.judge(client, pairs, block, f"judge-{cond}")
            valid = [(p, a, b) for p, (a, b) in zip(picks, pairs) if p is not None]
            out[cond] = {
                "valid": len(valid),
                "roberta": float(np.mean([p for p, _, _ in valid])),
                "llama": float(np.mean([p == (a["llama"] > b["llama"]) for p, a, b in valid])),
            }
        save(root / "judge.json", out)
        say(f"judge: {out['no_rubric']} vs {out['rubric']}")

    # 5. causal edits on the top LLM features
    if not (root / "edits.jsonl").exists():
        rng = random.Random(cfg.seed)
        llm = [f for f in features if 0.05 < result["features"][f["id"]]["mean"] < 0.95]
        llm.sort(key=lambda f: -abs(result["features"][f["id"]]["roberta"]["coef"]))
        jobs = []
        for f in llm[:cfg.edit_features]:
            for direction, need in (("remove", 1), ("add", 0)):
                pool = [t for t in texts if labels[t["id"]].get(f["id"]) == need]
                for t in rng.sample(pool, min(cfg.edits_per_direction, len(pool))):
                    jobs.append({"feature": f["id"], "question": f["question"], "direction": direction,
                                 "orig": t["id"], "text": t["text"]})
        for t in rng.sample(texts, cfg.control_edits):
            jobs.append({"feature": "control", "direction": "control", "orig": t["id"], "text": t["text"]})
        outs = steps.edit(client, jobs, "edit")
        rows = []
        for k, (j, out) in enumerate(zip(jobs, outs)):
            if out:
                rows.append({"id": f"e{k:05d}", "feature": j["feature"], "direction": j["direction"],
                             "orig": j["orig"], "text": out})
        # verify: relabel each edited text on its own feature
        fmap = {f["id"]: f for f in features}
        by_feature = {}
        for r in rows:
            if r["feature"] != "control":
                by_feature.setdefault(r["feature"], []).append(r)
        for fid, group in by_feature.items():
            got = steps.label(client, group, [fmap[fid]], 1, "verify")
            for r in group:
                r["verified_label"] = got[r["id"]].get(fid)
        data.write_jsonl(root / "edits.jsonl", rows)
        say(f"{len(rows)} edits written; spend ${client.spent:.2f}")
        subprocess.run(["bash", "/nlp/u/dhei/pangram-rubrics/sc/submit.sh", "edits", str(root), "4"], check=False)
    edits = data.read_jsonl(root / "edits.jsonl")
    escores = wait_for_scores(cfg, "edits", len(edits))
    causal = {}
    rng = np.random.default_rng(0)
    for r in edits:
        r["delta"] = {c: escores[r["id"]][c] - scores[r["orig"]][c] for c in CLASSIFIERS}
    for key in sorted({(r["feature"], r["direction"]) for r in edits}):
        group = [r for r in edits if (r["feature"], r["direction"]) == key]
        verified = [r for r in group if r["direction"] == "control"
                    or r.get("verified_label") == (1 if r["direction"] == "add" else 0)]
        entry = {"n": len(group), "verified": len(verified)}
        for c in CLASSIFIERS:
            d = np.array([r["delta"][c] for r in verified]) if verified else np.array([0.0])
            boots = [rng.choice(d, len(d)).mean() for _ in range(1000)]
            entry[c] = {"mean": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
                        "hi": float(np.percentile(boots, 97.5))}
        causal[f"{key[0]}/{key[1]}"] = entry
    save(root / "causal.json", causal)
    usage = data.read_jsonl(root / "tinker-usage.jsonl")
    by_tag = {}
    for u in usage:
        by_tag[u["tag"]] = by_tag.get(u["tag"], 0) + u["usd"]
    save(root / "cost.json", {"total": sum(by_tag.values()), "by_tag": by_tag, "calls": len(usage)})
    say(f"[bold green]done[/bold green]; Tinker spend ${client.spent:.2f}")


if __name__ == "__main__":
    main()
