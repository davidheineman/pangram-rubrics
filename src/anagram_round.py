import random

import data
import steps
from config import load
from run import fit, load_json, save, say, wait_for_scores
from tinker_client import Client


def main():
    # one proposal round driven by Anagram's own high-gap pairs, since rounds 1-2 were driven by RoBERTa
    cfg = load()
    root = cfg.path
    client = Client(root, cfg.budget_usd, cfg.workers)
    texts = data.read_jsonl(root / "texts.jsonl")
    scores = wait_for_scores(cfg, "texts", len(texts))
    features = load_json(root / "features_v1.json") + load_json(root / "features_v2.json")
    labels = load_json(root / "labels_v1.json")
    for tid, extra in load_json(root / "labels_v2.json").items():
        labels[tid].update(extra)
    if not (root / "features_v3.json").exists():
        rng = random.Random(cfg.seed + 3)
        by_prompt = {}
        for t in texts:
            if t["split"] == "train":
                by_prompt.setdefault(t["prompt_id"], []).append({**t, "score": scores[t["id"]]["anagram"]})
        pairs = []
        for group in by_prompt.values():
            group = sorted(group, key=lambda t: t["score"])
            if group[-1]["score"] - group[0]["score"] >= 0.3:
                pairs.append((group[-1], group[0]))
        rng.shuffle(pairs)
        n = cfg.pairs_per_batch
        batches = [pairs[i * n:(i + 1) * n] for i in range(cfg.propose_batches) if len(pairs) >= (i + 1) * n]
        say(f"anagram round: {len(pairs)} high-gap prompts, {len(batches)} batches")
        hyps = steps.propose(client, batches, "propose-v3")
        save(root / "hypotheses_v3.json", hyps)
        merged = steps.dedupe(client, hyps, 20, "dedupe-v3", exclude=features)
        for i, f in enumerate(merged):
            f["id"] = f"h{i:02d}"
            f["round"] = 3
        save(root / "features_v3.json", merged)
        say(f"{len(hyps)} hypotheses -> {len(merged)} features")
    new = load_json(root / "features_v3.json")
    if not (root / "labels_v3.json").exists():
        save(root / "labels_v3.json", steps.label(client, texts, new, cfg.label_chunk, "label-v3"))
    for tid, extra in load_json(root / "labels_v3.json").items():
        labels[tid].update(extra)
    result = fit(texts, scores, features + new, labels)
    save(root / "fit_v4.json", result)
    say("fit: " + ", ".join(f"{k} R²={v['r2']:.2f} acc={v['pair_acc']:.2f}" for k, v in result["models"].items()))
    say(f"[bold green]anagram round done[/bold green]; Tinker spend ${client.spent:.2f}")


if __name__ == "__main__":
    main()
