import data
from analysis import CLASSIFIERS, load_json, save
from config import load
from pipeline import forward_selection


def main():
    # greedy forward selection over every feature (pipeline.py stops at 10), for the log-scale curve in Figure 2
    cfg = load()
    root = cfg.path
    texts = data.read_jsonl(root / "texts.jsonl")
    scores = data.scores(cfg, "texts")
    texts = [t for t in texts if all(scores[t["id"]].get(c) is not None for c in CLASSIFIERS)]
    features = [f for r in ("r1", "r2", "r3") for f in load_json(root / f"features_{r}.json")]
    labels = load_json(root / "labels_r1.json")
    for r in ("r2", "r3"):
        for tid, v in load_json(root / f"labels_{r}.json").items():
            labels[tid].update(v)
    result = load_json(root / "fit.json")
    curve = forward_selection(texts, scores, features, labels, result, kmax=len(features) + 22)
    save(root / "forward_full.json", curve)
    for c, pts in curve.items():
        print(c, [(p["k"], round(p["pair_acc"], 3)) for p in pts if p["k"] in (1, 3, 10, 30, len(pts))])


if __name__ == "__main__":
    main()
