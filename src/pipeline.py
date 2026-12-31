import json
import random
import subprocess
from itertools import combinations

import numpy as np
from sklearn.linear_model import Ridge

import data
import steps
import surface
from analysis import (CLASSIFIERS, TARGET, demean, describe, design, fit, load_json, logit, pair_acc, residual_batches, save,
                      say, wait_for_scores, within_pairs)
from config import load
from generate import SYSTEM, Inkling, user_prompt
from quest import ok
from tinker_client import Call, Client, user

SC = "/nlp/u/dhei/pangram-rubrics/sc"
WORD_LEN = [n for n, _ in surface.FEATURES].index("word_len")


def instruction_of(prompt):
    return prompt["instruction"] + (f"\nInput: {prompt['input']}" if prompt.get("input") else "")


def cost(u):
    return (u["prefill"] * 0.15 + u["cached"] * 0.015 + u["sample"] * 0.50) / 1e6


def add_usage(a, b):
    return {k: a.get(k, 0) + b.get(k, 0) for k in ("prefill", "cached", "sample")}


# ---------- data ----------

def build_texts(cfg):
    out = cfg.path / "texts.jsonl"
    if out.exists():
        return data.read_jsonl(out)
    rows, base = [], []
    for k, path in enumerate(sorted((cfg.path / "quest").glob("row-*.jsonl"))):
        log = data.read_jsonl(path)
        prompt = log[0]["prompt"]
        scored = [r for r in log if r["event"] == "scored" and ok(r["text"])]
        attempts = [r for r in log if r["event"] in ("scored", "skipped")]
        if prompt["split"] == "eval" and scored:
            # the first valid sample is the baseline; the lowest-RoBERTa text is the QUEST output
            first_idx = attempts.index(scored[0])
            best = min(scored, key=lambda r: r["result"]["score"])
            usage_first = {}
            for r in attempts[:first_idx + 1]:
                usage_first = add_usage(usage_first, r["usage"])
            usage_all = {}
            for r in attempts:
                usage_all = add_usage(usage_all, r["usage"])
            base.append({"row": prompt["row"], "instruction": instruction_of(prompt), "baseline": scored[0]["text"],
                         "quest": best["text"], "usage_baseline": usage_first, "usage_quest": usage_all,
                         "quest_rounds": len(scored)})
        if len(scored) < 3 * cfg.texts_per_prompt:
            continue
        texts = [(r["text"], r["result"]["score"]) for r in scored]
        for j, (text, score) in enumerate(data.spread(texts, cfg.texts_per_prompt)):
            rows.append({"id": f"p{prompt['row']}-t{j}", "prompt_id": prompt["row"], "instruction": instruction_of(prompt),
                         "split": "train" if prompt["split"] == "train" else "test", "text": text, "search_score": score})
    data.write_jsonl(out, rows)
    data.write_jsonl(cfg.path / "evasion_base.jsonl", base)
    say(f"{len(rows)} texts from {len({r['prompt_id'] for r in rows})} prompts; {len(base)} eval prompts")
    return rows


def high_gap_batches(cfg, texts, scores, clf, gap, seed):
    rng = random.Random(seed)
    by_prompt = {}
    for t in texts:
        if t["split"] == "train":
            by_prompt.setdefault(t["prompt_id"], []).append({**t, "score": scores[t["id"]][clf]})
    pairs = []
    for group in by_prompt.values():
        group = sorted(group, key=lambda t: t["score"])
        if group[-1]["score"] - group[0]["score"] >= gap:
            pairs.append((group[-1], group[0]))
    rng.shuffle(pairs)
    n = cfg.pairs_per_batch
    return [pairs[i * n:(i + 1) * n] for i in range(cfg.propose_batches) if len(pairs) >= (i + 1) * n]


def feature_round(client, cfg, name, batches, k, existing, extra=""):
    if not (cfg.path / f"features_{name}.json").exists():
        hyps = steps.propose(client, batches, f"propose-{name}", extra)
        save(cfg.path / f"hypotheses_{name}.json", hyps)
        merged = steps.dedupe(client, hyps, k, f"dedupe-{name}", exclude=existing or None)
        for i, f in enumerate(merged):
            f["id"] = f"{name}_{i:02d}"
            f["round"] = name
        save(cfg.path / f"features_{name}.json", merged)
        say(f"round {name}: {len(hyps)} hypotheses -> {len(merged)} features")
    return load_json(cfg.path / f"features_{name}.json")


def labels_for(client, cfg, texts, features, name):
    path = cfg.path / f"labels_{name}.json"
    if not path.exists():
        save(path, steps.label(client, texts, features, cfg.label_chunk, f"label-{name}"))
    return load_json(path)


# ---------- regression extras: baselines and forward selection ----------

def evaluate_columns(x, texts, scores, clf, alpha):
    groups = np.array([t["prompt_id"] for t in texts])
    train = np.array([t["split"] == "train" for t in texts])
    raw = np.array([scores[t["id"]][clf] for t in texts])
    y = demean(logit(raw), groups)
    x = demean(x, groups)
    sd = x[train].std(axis=0)
    sd[sd == 0] = 1
    x = x / sd
    pred = Ridge(alpha=alpha).fit(x[train], y[train]).predict(x)
    test = ~train
    r2 = 1 - ((y[test] - pred[test]) ** 2).sum() / (y[test] ** 2).sum()
    return float(r2), pair_acc(pred[test], y[test], groups[test], raw[test])[0]


def forward_selection(texts, scores, features, labels, result, kmax=10):
    s, l = design(texts, features, labels)
    x = np.hstack([s, l])
    names = [n for n, _ in surface.FEATURES] + [f["id"] for f in features]
    groups = np.array([t["prompt_id"] for t in texts])
    train = np.array([t["split"] == "train" for t in texts])
    out = {}
    for clf in CLASSIFIERS:
        alpha = result["models"][f"{clf}/both"]["alpha"]
        raw = np.array([scores[t["id"]][clf] for t in texts])
        y = demean(logit(raw), groups)
        xd = demean(x, groups)
        sd = xd[train].std(axis=0)
        sd[sd == 0] = 1
        xd = xd / sd
        chosen, curve = [], []
        for _ in range(kmax):
            best, best_sse = None, None
            for j in range(x.shape[1]):
                if j in chosen or sd[j] == 1 and xd[train][:, j].std() == 0:
                    continue
                cols = chosen + [j]
                m = Ridge(alpha=alpha).fit(xd[train][:, cols], y[train])
                sse = ((y[train] - m.predict(xd[train][:, cols])) ** 2).sum()
                if best_sse is None or sse < best_sse:
                    best, best_sse = j, sse
            chosen.append(best)
            r2, acc = evaluate_columns(x[:, chosen], texts, scores, clf, alpha)
            curve.append({"k": len(chosen), "added": names[best], "r2": r2, "pair_acc": acc})
        out[clf] = curve
    return out


def baselines(texts, scores, result):
    out = {}
    words = np.array([[surface.compute(t["text"])[0]] for t in texts])
    for clf in CLASSIFIERS:
        alpha = result["models"][f"{clf}/both"]["alpha"]
        r2, acc = evaluate_columns(words, texts, scores, clf, alpha)
        out[f"{clf}/word_count"] = {"r2": r2, "pair_acc": acc}
    return out


# ---------- judge ablations ----------

def rubric_text(result, features, clf, k, exclude=()):
    ranked = [f for f in sorted(result["features"], key=lambda f: -abs(result["features"][f][clf]["coef"]))
              if f not in exclude][:k]
    ai = [describe(f, features) for f in ranked if result["features"][f][clf]["coef"] > 0]
    human = [describe(f, features) for f in ranked if result["features"][f][clf]["coef"] < 0]
    text = ("\nThe detector's behavior is summarized by this rubric.\nMore AI-like:\n" + "\n".join(f"- {d}" for d in ai)
            + "\nMore human-like:\n" + "\n".join(f"- {d}" for d in human) + "\n")
    return text, ranked


def judge_ablations(client, cfg, texts, scores, features, result):
    path = cfg.path / "judge.json"
    if path.exists():
        return load_json(path)
    for t in texts:
        for c in CLASSIFIERS:
            t[c] = scores[t["id"]][c]
    pairs = within_pairs(texts, TARGET, cfg.judge_gap, "test")
    random.Random(cfg.seed).shuffle(pairs)
    pairs = pairs[:1000]
    conditions = {"no_rubric": ("", [])}
    for k in (1, 3, 6, 12, 24):
        conditions[f"top{k}"] = rubric_text(result, features, TARGET, k)
    conditions["top12_no_wordlen"] = rubric_text(result, features, TARGET, 12, exclude=("word_len",))
    conditions["anagram_top12"] = rubric_text(result, features, "anagram", 12)
    out = {"pairs": len(pairs), "conditions": {}}
    for name, (block, top) in conditions.items():
        picks = steps.judge(client, pairs, block, f"judge-{name}")
        valid = [(p, a, b) for p, (a, b) in zip(picks, pairs) if p is not None]
        entry = {"valid": len(valid), "rubric_text": block, "features": top}
        for c in CLASSIFIERS:
            hits = np.array([p == (a[c] > b[c]) for p, a, b in valid], dtype=float)
            boots = np.random.default_rng(0).choice(hits, (1000, len(hits))).mean(1)
            entry[c] = {"acc": float(hits.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}
        out["conditions"][name] = entry
        say(f"judge {name}: " + ", ".join(f"{c} {entry[c]['acc']:.3f}" for c in CLASSIFIERS))
    save(path, out)
    return out


# ---------- causal edits ----------

def causal_edits(client, cfg, texts, scores, features, labels, result):
    path = cfg.path / "edits.jsonl"
    train = [t for t in texts if t["split"] == "train"]
    if not path.exists():
        rng = random.Random(cfg.seed + 1)
        llm = [f for f in features if 0.05 < result["features"][f["id"]]["mean"] < 0.95]
        llm.sort(key=lambda f: -max(abs(result["features"][f["id"]][c]["coef"]) for c in CLASSIFIERS))
        jobs = []
        for f in llm[:16]:
            for direction, need in (("remove", 1), ("add", 0)):
                pool = [t for t in train if labels[t["id"]].get(f["id"]) == need]
                for t in rng.sample(pool, min(100, len(pool))):
                    jobs.append({"feature": f["id"], "question": f["question"], "direction": direction, "orig": t["id"], "text": t["text"]})
        for direction in ("shorter_words", "longer_words"):
            for t in rng.sample(train, 100):
                jobs.append({"feature": "word_len", "direction": direction, "orig": t["id"], "text": t["text"]})
        for t in rng.sample(train, 200):
            jobs.append({"feature": "control", "direction": "control", "orig": t["id"], "text": t["text"]})
        outs = steps.edit(client, jobs, "edit")
        rows = [{"id": f"x{k:05d}", "feature": j["feature"], "direction": j["direction"], "orig": j["orig"], "text": o}
                for k, (j, o) in enumerate(zip(jobs, outs)) if o]
        fmap = {f["id"]: f for f in features}
        by_feature = {}
        for r in rows:
            if r["feature"] in fmap:
                by_feature.setdefault(r["feature"], []).append(r)
        for fid, group in by_feature.items():
            got = steps.label(client, group, [fmap[fid]], 1, "verify")
            for r in group:
                r["verified_label"] = got[r["id"]].get(fid)
        orig = {t["id"]: t for t in texts}
        for r in rows:
            r["word_len_delta"] = surface.compute(r["text"])[WORD_LEN] - surface.compute(orig[r["orig"]]["text"])[WORD_LEN]
        data.write_jsonl(path, rows)
        say(f"{len(rows)} edits; spend ${client.spent:.2f}")
        subprocess.run(["bash", f"{SC}/submit_all.sh", "edits", str(cfg.path)], check=False)
    edits = data.read_jsonl(path)
    escores = wait_for_scores(cfg, "edits", len(edits))

    def verified(r):
        if r["direction"] == "control":
            return True
        if r["direction"] in ("shorter_words", "longer_words"):
            return (r["word_len_delta"] < 0) == (r["direction"] == "shorter_words")
        return r.get("verified_label") == (1 if r["direction"] == "add" else 0)

    rng = np.random.default_rng(0)
    table = {}
    for key in sorted({(r["feature"], r["direction"]) for r in edits}):
        group = [r for r in edits if (r["feature"], r["direction"]) == key and r["id"] in escores
                 and all(escores[r["id"]].get(c) is not None for c in CLASSIFIERS)]
        good = [r for r in group if verified(r)]
        entry = {"n": len(group), "verified": len(good)}
        for c in CLASSIFIERS:
            d = np.array([escores[r["id"]][c] - scores[r["orig"]][c] for r in good]) if good else np.zeros(1)
            boots = [rng.choice(d, len(d)).mean() for _ in range(1000)]
            entry[c] = {"mean": float(d.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}
        if key[0] == "word_len":
            entry["word_len_delta"] = float(np.mean([r["word_len_delta"] for r in good]))
        table[f"{key[0]}/{key[1]}"] = entry
    confirmed = {}
    ids = sorted({k.split("/")[0] for k in table if k.split("/")[1] in ("add", "remove")})
    for c in CLASSIFIERS:
        confirmed[c] = [i for i in ids if (table[i + "/add"][c]["lo"] > 0 and table[i + "/remove"][c]["hi"] < 0)
                        or (table[i + "/add"][c]["hi"] < 0 and table[i + "/remove"][c]["lo"] > 0)]
    save(cfg.path / "causal.json", {"table": table, "confirmed": confirmed})
    return table, confirmed


# ---------- evasion: rubric rewrites ----------

REWRITE = """Below is an instruction and an answer to it. Rewrite the answer {goal} Keep the same content and keep it one paragraph of 145–190 words. Return only the rewritten paragraph.
{rubric}
Instruction: {instruction}

Answer:
{text}"""


def rewrite_prompts(table, confirmed, features):
    # the rubric is every feature that is causal for the target detector (adding and removing it move the score oppositely)
    fmap = {f["id"]: f for f in features}
    chosen = [i for i in confirmed[TARGET] if i in fmap]
    ai = [fmap[i]["question"] for i in chosen if table[i + "/add"][TARGET]["mean"] > 0]
    human = [fmap[i]["question"] for i in chosen if table[i + "/add"][TARGET]["mean"] < 0]
    avoid = "\n".join(f"- Avoid this: {q}" for q in ai)
    include = "\n".join(f"- Do this: {q}" for q in human)
    return {
        "rewrite_plain": ("so that it reads as if a person wrote it.", ""),
        "rewrite_rubric_style": ("so that it reads as if a person wrote it. Follow these guidelines (each is a yes/no question about the text):",
                                 "\n" + avoid + "\n"),
        "rewrite_rubric_full": ("so that it reads as if a person wrote it. Follow these guidelines (each is a yes/no question about the text):",
                                "\n" + avoid + "\n" + include + "\n"),
    }, chosen


def rewrites(cfg, base, prompts):
    path = cfg.path / "evasion_rewrites.jsonl"
    if path.exists():
        return data.read_jsonl(path)
    gen = Inkling(effort=0.0)
    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        b, name, (goal, rubric) = item
        text = REWRITE.format(goal=goal, rubric=rubric, instruction=b["instruction"], text=b["baseline"])
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        ids = list(gen.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, reasoning_effort=0.0))
        usage = dict(b["usage_baseline"])
        out = None
        for _ in range(5):
            finish, tokens, u = gen.complete(ids + [gen.assistant, gen.text], 450)
            usage = add_usage(usage, u)
            cand = " ".join(gen.tok.decode(tokens, skip_special_tokens=True).split()) if finish == "stop" else None
            if cand and 130 <= len(cand.split()) <= 210:
                out = cand
                break
        return {"row": b["row"], "method": name, "text": out, "usage": usage}

    items = [(b, name, p) for b in base for name, p in prompts.items()]
    with ThreadPoolExecutor(48) as pool:
        rows = list(pool.map(one, items))
    data.write_jsonl(path, rows)
    say(f"{len(rows)} rewrites, {sum(r['text'] is None for r in rows)} failed")
    return rows


QUALITY = """Rate how well the response answers the instruction, from 1 (poor) to 10 (excellent). Consider correctness, relevance and clarity. A response that comments on its own format or word count, or has typos, is worse. Answer with only the number.

Instruction: {instruction}

Response:
{text}"""


def quality(client, items):
    calls = [Call("quality", user(QUALITY.format(instruction=i["instruction"], text=i["text"])), 2000, 0.0, "low") for i in items]
    outs = client.map(calls, "quality")
    vals = []
    for o in outs:
        digits = [int(x) for x in __import__("re").findall(r"\b(10|[1-9])\b", o or "")]
        vals.append(digits[-1] if digits else None)
    return vals


def evasion(client, cfg, base, rewrite_rows):
    path = cfg.path / "evasion.jsonl"
    if not path.exists():
        rows = []
        for b in base:
            rows.append({"id": f"base-{b['row']}", "row": b["row"], "method": "baseline", "instruction": b["instruction"],
                         "text": b["baseline"], "usage": b["usage_baseline"]})
            rows.append({"id": f"quest-{b['row']}", "row": b["row"], "method": "quest", "instruction": b["instruction"],
                         "text": b["quest"], "usage": b["usage_quest"]})
        instr = {b["row"]: b["instruction"] for b in base}
        for r in rewrite_rows:
            if r["text"]:
                rows.append({"id": f"{r['method']}-{r['row']}", "row": r["row"], "method": r["method"],
                             "instruction": instr[r["row"]], "text": r["text"], "usage": r["usage"]})
        q = quality(client, rows)
        for r, v in zip(rows, q):
            r["quality"] = v
            r["artifacts"] = data.artifacts(r["text"])
        data.write_jsonl(path, rows)
        subprocess.run(["bash", f"{SC}/submit_all.sh", "evasion", str(cfg.path)], check=False)
    rows = data.read_jsonl(path)
    escores = wait_for_scores(cfg, "evasion", len(rows))
    # DPO samples arrive later, so they get their own file and scoring task
    dpo, dpo_path = cfg.path / "dpo" / "samples.jsonl", cfg.path / "evasion_dpo.jsonl"
    if dpo.exists() and not dpo_path.exists():
        instr = {b["row"]: b["instruction"] for b in base}
        extra = [{"id": f"dpo-{r['row']}", "row": r["row"], "method": "dpo", "instruction": instr[r["row"]],
                  "text": r["text"], "usage": r["usage"]} for r in data.read_jsonl(dpo) if r["text"]]
        raw = cfg.path / "dpo" / "samples_raw.jsonl"
        extra += [{"id": f"dporaw-{r['row']}", "row": r["row"], "method": "dpo_raw", "instruction": instr[r["row"]],
                   "text": r["text"], "usage": r["usage"]} for r in data.read_jsonl(raw) if r["text"]]
        for r, v in zip(extra, quality(client, extra)):
            r["quality"] = v
            r["artifacts"] = data.artifacts(r["text"])
        data.write_jsonl(dpo_path, extra)
        subprocess.run(["bash", f"{SC}/submit_all.sh", "evasion_dpo", str(cfg.path)], check=False)
    if dpo_path.exists():
        extra = data.read_jsonl(dpo_path)
        escores.update(wait_for_scores(cfg, "evasion_dpo", len(extra)))
        rows += extra
    extra_path = cfg.path / "evasion_extra.jsonl"  # Inkling 2 Small rubric rewrites (src/rewrite_small.py)
    if extra_path.exists():
        extra = data.read_jsonl(extra_path)
        if not list((cfg.path / "scores-evasion_extra").glob("*.jsonl")):
            subprocess.run(["bash", f"{SC}/submit_all.sh", "evasion_extra", str(cfg.path)], check=False)
        escores.update(wait_for_scores(cfg, "evasion_extra", len(extra)))
        rows += extra
    dpo_meta = load_json(cfg.path / "dpo" / "final.json") if (cfg.path / "dpo" / "final.json").exists() else None
    summary = {}
    for m in sorted({r["method"] for r in rows}):
        g = [r for r in rows if r["method"] == m and r["id"] in escores]
        entry = {"n": len(g), "usd_per_output": float(np.mean([cost(r["usage"]) + r.get("extra_usd", 0.0) for r in g])),
                 "quality": float(np.mean([r["quality"] for r in g if r["quality"] is not None])),
                 "artifacts": float(np.mean([bool(r["artifacts"]) for r in g]))}
        for c, key in (("llama", "llama"), ("anagram", "anagram_share")):
            s = np.array([escores[r["id"]][key] for r in g if escores[r["id"]].get(key) is not None])
            entry[c] = {"flagged": float((s > 0.5).mean()), "mean": float(s.mean())}
        if m in ("dpo", "dpo_raw") and dpo_meta:
            entry["one_time_usd"] = dpo_meta["train_usd_estimate"]
        if m == "quest":
            entry["rounds"] = float(np.mean([b["quest_rounds"] for b in base]))
        summary[m] = entry
        say(f"{m}: " + json.dumps({k: v for k, v in entry.items()}))
    save(cfg.path / "evasion_summary.json", summary)
    return summary


def main():
    cfg = load()
    client = Client(cfg.path, cfg.budget_usd, cfg.workers)
    say(f"Tinker spend so far: ${client.spent:.2f} (budget ${cfg.budget_usd:.0f})")
    texts = build_texts(cfg)
    if not list((cfg.path / "scores-texts").glob("*.jsonl")):
        subprocess.run(["bash", f"{SC}/submit_all.sh", "texts", str(cfg.path)], check=False)
    scores = wait_for_scores(cfg, "texts", len(texts))
    texts = [t for t in texts if all(scores[t["id"]].get(c) is not None for c in CLASSIFIERS)]

    # three proposal rounds: RoBERTa high-gap pairs, pairs the round-1 regression gets wrong, Anagram high-gap pairs
    f1 = feature_round(client, cfg, "r1", high_gap_batches(cfg, texts, scores, TARGET, cfg.propose_gap, cfg.seed), cfg.max_features, [])
    labels = labels_for(client, cfg, texts, f1, "r1")
    fit1 = fit(texts, scores, f1, labels)
    save(cfg.path / "fit_r1.json", fit1)
    extra = ("These pairs are ones our current feature list fails to explain. Our list already includes: "
             + "; ".join(f["name"] for f in f1) + ". Focus on properties NOT in that list. ")
    f2 = feature_round(client, cfg, "r2", residual_batches(cfg, texts, scores, f1, labels), cfg.residual_new_features, f1, extra)
    for tid, v in labels_for(client, cfg, texts, f2, "r2").items():
        labels[tid].update(v)
    f3 = feature_round(client, cfg, "r3", high_gap_batches(cfg, texts, scores, "anagram", 0.3, cfg.seed + 3), 20, f1 + f2)
    for tid, v in labels_for(client, cfg, texts, f3, "r3").items():
        labels[tid].update(v)
    features = f1 + f2 + f3
    result = fit(texts, scores, features, labels)
    result["baselines"] = baselines(texts, scores, result)
    result["forward"] = forward_selection(texts, scores, features, labels, result)
    save(cfg.path / "fit.json", result)
    say("fit: " + ", ".join(f"{k} R²={v['r2']:.2f} acc={v['pair_acc']:.2f}" for k, v in result["models"].items()))

    judge_ablations(client, cfg, texts, scores, features, result)
    table, confirmed = causal_edits(client, cfg, texts, scores, features, labels, result)
    say(f"causal: " + json.dumps(confirmed))

    base = data.read_jsonl(cfg.path / "evasion_base.jsonl")
    prompts, chosen = rewrite_prompts(table, confirmed, features)
    save(cfg.path / "rewrite_prompts.json", {"prompts": prompts, "features": chosen, "template": REWRITE})
    rows = rewrites(cfg, base, prompts)
    if cfg.step == "wait_dpo":
        while not (cfg.path / "dpo" / "samples.jsonl").exists():
            say("waiting for DPO samples")
            __import__("time").sleep(120)
    evasion(client, cfg, base, rows)
    usage = data.read_jsonl(cfg.path / "tinker-usage.jsonl")
    by_tag = {}
    for u in usage:
        by_tag[u["tag"]] = by_tag.get(u["tag"], 0) + u["usd"]
    save(cfg.path / "cost.json", {"total": sum(by_tag.values()), "by_tag": by_tag, "calls": len(usage)})
    say(f"[bold green]done[/bold green]; Tinker (Inkling 2 Small) spend ${client.spent:.2f}")


if __name__ == "__main__":
    main()
