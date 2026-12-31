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
CLASSIFIERS = ("llama", "anagram")  # OpenPangram (EditLens Llama-3B) and Anagram-0.8B
TARGET = "llama"  # the detector the QUEST search and DPO optimize against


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
    raw = np.array([scores[t["id"]][TARGET] for t in texts])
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
