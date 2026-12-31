import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import data
import steps
from config import load
from pipeline import REWRITE
from tinker_client import Call, Client, user


def main():
    # stronger rubric rewrites: the rubric prompt sent to Inkling 2 Small, and the rubric applied as one targeted edit per item
    cfg = load()
    root = cfg.path
    client = Client(root, cfg.budget_usd, cfg.workers)
    base = data.read_jsonl(root / "evasion_base.jsonl")
    rp = json.loads((root / "rewrite_prompts.json").read_text())
    feats = {f["id"]: f for r in ("r1", "r2", "r3") for f in json.loads((root / f"features_{r}.json").read_text())}
    causal = json.loads((root / "causal.json").read_text())["table"]
    goal, rubric = rp["prompts"]["rewrite_rubric_full"]
    out = root / "evasion_extra.jsonl"
    if out.exists():
        return

    def spent(fn):
        before = client.spent
        result = fn()
        return result, client.spent - before

    rows = []
    # 1) one call to Inkling 2 Small with the rubric prompt
    calls = [Call("rewrite-small", user(REWRITE.format(goal=goal, rubric=rubric, instruction=b["instruction"], text=b["baseline"])),
                  4000, 0.7, "low") for b in base]
    start = client.spent
    outs = client.map(calls, "rewrite-small")
    per = (client.spent - start) / max(1, len(base))
    for b, o in zip(base, outs):
        text = " ".join((o or "").split()) or None
        if text and 130 <= len(text.split()) <= 210:
            rows.append({"id": f"rewrite_rubric_small-{b['row']}", "row": b["row"], "method": "rewrite_rubric_small",
                         "instruction": b["instruction"], "text": text, "usage": b["usage_baseline"], "extra_usd": per})

    # 2) one targeted edit per rubric item, applied in sequence (direction from the causal edits on OpenPangram)
    items = [(feats[i]["question"], "remove" if causal[i + "/add"]["llama"]["mean"] > 0 else "add") for i in rp["features"]]

    def chain(b):
        text, usd = b["baseline"], 0.0
        for k, (question, direction) in enumerate(items):
            prompt = steps.EDIT[direction].format(question=question) + steps.EDIT_TAIL.format(text=text)
            before = client.spent
            o = client(Call("rewrite-edits", user(prompt), 4000, 0.7, "low", k))
            usd += client.spent - before
            if o:
                text = " ".join(o.strip().strip("<>").split())
        return text, usd

    with ThreadPoolExecutor(48) as pool:
        results = list(pool.map(chain, base))
    for b, (text, usd) in zip(base, results):
        if text and 100 <= len(text.split()) <= 260:
            rows.append({"id": f"rewrite_edits_small-{b['row']}", "row": b["row"], "method": "rewrite_edits_small",
                         "instruction": b["instruction"], "text": text, "usage": b["usage_baseline"], "extra_usd": usd})
    from pipeline import quality
    for r, v in zip(rows, quality(client, rows)):
        r["quality"] = v
        r["artifacts"] = data.artifacts(r["text"])
    data.write_jsonl(out, rows)
    print(f"{len(rows)} extra rewrites; spend ${client.spent:.2f}")


if __name__ == "__main__":
    main()
