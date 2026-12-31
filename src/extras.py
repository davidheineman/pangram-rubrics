import random
import subprocess

import numpy as np

import data
import steps
import surface
from config import load
from run import CLASSIFIERS, describe, fit, load_json, save, say, wait_for_scores, within_pairs
from tinker_client import Client

ROOT_SC = "/nlp/u/dhei/pangram-rubrics/sc"
WORD_LEN = surface.FEATURES.index(("word_len", "mean word length (chars)"))


def rubric(result, features, clf, k, exclude=()):
    ranked = [f for f in sorted(result["features"], key=lambda f: -abs(result["features"][f][clf]["coef"]))
              if f not in exclude][:k]
    ai = [describe(f, features) for f in ranked if result["features"][f][clf]["coef"] > 0]
    human = [describe(f, features) for f in ranked if result["features"][f][clf]["coef"] < 0]
    text = ("\nThe detector's behavior is summarized by this rubric.\nMore AI-like:\n" + "\n".join(f"- {d}" for d in ai)
            + "\nMore human-like:\n" + "\n".join(f"- {d}" for d in human) + "\n")
    return text, ranked


def causal_table(edits, escores, scores, verified_fn):
    rng = np.random.default_rng(0)
    table = {}
    for key in sorted({(r["feature"], r["direction"]) for r in edits}):
        group = [r for r in edits if (r["feature"], r["direction"]) == key and r["id"] in escores
                 and all(escores[r["id"]].get(c) is not None for c in CLASSIFIERS)]
        verified = [r for r in group if verified_fn(r)]
        entry = {"n": len(group), "verified": len(verified)}
        for c in CLASSIFIERS:
            d = np.array([escores[r["id"]][c] - scores[r["orig"]][c] for r in verified]) if verified else np.zeros(1)
            boots = [rng.choice(d, len(d)).mean() for _ in range(1000)]
            entry[c] = {"mean": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
                        "hi": float(np.percentile(boots, 97.5))}
        table[f"{key[0]}/{key[1]}"] = entry
    return table


def main():
    cfg = load()
    root = cfg.path
    client = Client(root, cfg.budget_usd, cfg.workers)
    texts = data.read_jsonl(root / "texts.jsonl")
    scores = wait_for_scores(cfg, "texts", len(texts))
    features = load_json(root / "features_v1.json") + load_json(root / "features_v2.json")
    labels = load_json(root / "labels_v1.json")
    for tid, extra in load_json(root / "labels_v2.json").items():
        labels[tid].update(extra)
    result = fit(texts, scores, features, labels)
    save(root / "fit_v3.json", result)
    say("fit: " + ", ".join(f"{k} R²={v['r2']:.2f} acc={v['pair_acc']:.2f}" for k, v in result["models"].items()))

    # judge ablations on 1000 held-out pairs (the first 500 match the original judge run)
    for t in texts:
        for c in CLASSIFIERS:
            t[c] = scores[t["id"]][c]
    pairs = within_pairs(texts, "roberta", cfg.judge_gap, "test")
    random.Random(cfg.seed).shuffle(pairs)
    pairs = pairs[:1000]
    conditions = {"no_rubric": ("", [])}
    for k in (3, 6, 12, 24):
        conditions[f"roberta_top{k}"] = rubric(result, features, "roberta", k)
    conditions["roberta_top12_no_wordlen"] = rubric(result, features, "roberta", 12, exclude=("word_len",))
    conditions["llama_top12"] = rubric(result, features, "llama", 12)
    conditions["anagram_top12"] = rubric(result, features, "anagram", 12)
    judged = {"pairs": len(pairs), "conditions": {}}
    for name, (block, top) in conditions.items():
        tag = "judge-no_rubric" if name == "no_rubric" else ("judge-rubric" if name == "roberta_top12" else f"judge-{name}")
        picks = steps.judge(client, pairs, block, tag)
        valid = [(p, a, b) for p, (a, b) in zip(picks, pairs) if p is not None]
        entry = {"valid": len(valid), "rubric_text": block, "features": top}
        for c in CLASSIFIERS:
            hits = np.array([p == (a[c] > b[c]) for p, a, b in valid], dtype=float)
            boots = np.random.default_rng(0).choice(hits, (1000, len(hits))).mean(1)
            entry[c] = {"acc": float(hits.mean()), "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5))}
        judged["conditions"][name] = entry
        say(f"judge {name}: " + ", ".join(f"{c} {entry[c]['acc']:.3f}" for c in CLASSIFIERS))
    save(root / "judge_v2.json", judged)

    # bigger causal set: top 16 LLM features by max |coef| over detectors, 100 edits per direction, plus word length
    if not (root / "edits2.jsonl").exists():
        rng = random.Random(cfg.seed + 1)
        llm = [f for f in features if 0.05 < result["features"][f["id"]]["mean"] < 0.95]
        llm.sort(key=lambda f: -max(abs(result["features"][f["id"]][c]["coef"]) for c in CLASSIFIERS))
        jobs = []
        for f in llm[:16]:
            for direction, need in (("remove", 1), ("add", 0)):
                pool = [t for t in texts if labels[t["id"]].get(f["id"]) == need]
                for t in rng.sample(pool, min(100, len(pool))):
                    jobs.append({"feature": f["id"], "question": f["question"], "direction": direction,
                                 "orig": t["id"], "text": t["text"]})
        for direction in ("shorter_words", "longer_words"):
            for t in rng.sample(texts, 100):
                jobs.append({"feature": "word_len", "direction": direction, "orig": t["id"], "text": t["text"]})
        for t in rng.sample(texts, 200):
            jobs.append({"feature": "control", "direction": "control", "orig": t["id"], "text": t["text"]})
        outs = steps.edit(client, jobs, "edit2")
        rows = [{"id": f"x{k:05d}", "feature": j["feature"], "direction": j["direction"], "orig": j["orig"], "text": out}
                for k, (j, out) in enumerate(zip(jobs, outs)) if out]
        fmap = {f["id"]: f for f in features}
        by_feature = {}
        for r in rows:
            if r["feature"] in fmap:
                by_feature.setdefault(r["feature"], []).append(r)
        for fid, group in by_feature.items():
            got = steps.label(client, group, [fmap[fid]], 1, "verify2")
            for r in group:
                r["verified_label"] = got[r["id"]].get(fid)
        orig = {t["id"]: t for t in texts}
        for r in rows:
            r["word_len_delta"] = surface.compute(r["text"])[WORD_LEN] - surface.compute(orig[r["orig"]]["text"])[WORD_LEN]
            r["words_delta"] = surface.compute(r["text"])[0] - surface.compute(orig[r["orig"]]["text"])[0]
        data.write_jsonl(root / "edits2.jsonl", rows)
        say(f"{len(rows)} edits written; spend ${client.spent:.2f}")
        subprocess.run(["bash", f"{ROOT_SC}/submit_all.sh", "edits2", str(root)], check=False)
    edits = data.read_jsonl(root / "edits2.jsonl")
    escores = wait_for_scores(cfg, "edits2", len(edits))

    def verified(r):
        if r["direction"] == "control":
            return True
        if r["direction"] == "shorter_words":
            return r["word_len_delta"] < 0
        if r["direction"] == "longer_words":
            return r["word_len_delta"] > 0
        return r.get("verified_label") == (1 if r["direction"] == "add" else 0)

    table = causal_table(edits, escores, scores, verified)
    wl = [r for r in edits if r["feature"] == "word_len"]
    for d in ("shorter_words", "longer_words"):
        g = [r for r in wl if r["direction"] == d]
        table[f"word_len/{d}"]["word_len_delta"] = float(np.mean([r["word_len_delta"] for r in g]))
        table[f"word_len/{d}"]["words_delta"] = float(np.mean([r["words_delta"] for r in g]))
    save(root / "causal_v2.json", table)
    usage = data.read_jsonl(root / "tinker-usage.jsonl")
    by_tag = {}
    for u in usage:
        by_tag[u["tag"]] = by_tag.get(u["tag"], 0) + u["usd"]
    save(root / "cost.json", {"total": sum(by_tag.values()), "by_tag": by_tag, "calls": len(usage)})
    say(f"[bold green]extras done[/bold green]; Tinker spend ${client.spent:.2f}")


if __name__ == "__main__":
    main()
