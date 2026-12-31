import json
from concurrent.futures import ThreadPoolExecutor

import data
import steps
from config import load
from pipeline import ok, quality
from tinker_client import Call, Client, user

BUDGETS = (1, 5, 10, 25, 50, 100)
ITEMS = (1, 3, 6)


def quest_budgets(root):
    # best answer after r scored rounds of each held-out prompt's search, and what those r rounds cost
    rows = []
    for path in sorted((root / "quest").glob("row-*.jsonl")):
        log = data.read_jsonl(path)
        prompt = log[0]["prompt"]
        if prompt["split"] != "eval":
            continue
        instruction = prompt["instruction"] + (f"\nInput: {prompt['input']}" if prompt.get("input") else "")
        usage, scored, best = {"prefill": 0, "cached": 0, "sample": 0}, 0, None
        for r in log[1:]:
            for k in usage:
                usage[k] += r["usage"][k]
            if r["event"] != "scored" or not ok(r["text"]):
                continue
            scored += 1
            if best is None or r["result"]["score"] < best["result"]["score"]:
                best = r
            if scored in BUDGETS:
                rows.append({"id": f"quest{scored}-{prompt['row']}", "row": prompt["row"], "method": f"quest_{scored}",
                             "instruction": instruction, "text": best["text"], "usage": dict(usage)})
    return rows


def rubric_chain(root, client):
    # apply the rubric one item at a time (largest causal effect on OpenPangram first), recording the answer after 1, 3, 6 items
    base = data.read_jsonl(root / "evasion_base.jsonl")
    rp = json.loads((root / "rewrite_prompts.json").read_text())
    feats = {f["id"]: f for r in ("r1", "r2", "r3") for f in json.loads((root / f"features_{r}.json").read_text())}
    table = json.loads((root / "causal.json").read_text())["table"]
    effect = lambda i: abs(table[i + "/add"]["llama"]["mean"] - table[i + "/remove"]["llama"]["mean"])
    order = sorted(rp["features"], key=effect, reverse=True)
    items = [(feats[i]["question"], "remove" if table[i + "/add"]["llama"]["mean"] > 0 else "add") for i in order]

    def chain(b):
        text, out = b["baseline"], {}
        for k, (question, direction) in enumerate(items, 1):
            prompt = steps.EDIT[direction].format(question=question) + steps.EDIT_TAIL.format(text=text)
            o = client(Call("rubric-chain", user(prompt), 4000, 0.7, "low", k))
            if o:
                text = " ".join(o.strip().strip("<>").split())
            if k in ITEMS:
                out[k] = text
        return out

    with ThreadPoolExecutor(48) as pool:
        results = list(pool.map(chain, base))
    usage = data.read_jsonl(root / "tinker-usage.jsonl")
    per_call = sum(u["usd"] for u in usage if u["tag"] == "rubric-chain") / max(1, sum(u["tag"] == "rubric-chain" for u in usage))
    rows = []
    for b, out in zip(base, results):
        for k, text in out.items():
            if text and 100 <= len(text.split()) <= 260:
                rows.append({"id": f"rubric{k}-{b['row']}", "row": b["row"], "method": f"rubric_edits_{k}", "instruction": b["instruction"],
                             "text": text, "usage": b["usage_baseline"], "extra_usd": per_call * k})
    return rows, [feats[i]["name"] for i in order]


def main():
    cfg = load()
    root = cfg.path
    client = Client(root, cfg.budget_usd, cfg.workers)
    if not (root / "evasion_questr.jsonl").exists():
        rows = quest_budgets(root)
        for r, v in zip(rows, quality(client, rows)):
            r["quality"], r["artifacts"] = v, data.artifacts(r["text"])
        data.write_jsonl(root / "evasion_questr.jsonl", rows)
        print(f"{len(rows)} QUEST-budget rows")
    if not (root / "evasion_rubric.jsonl").exists():
        rows, order = rubric_chain(root, client)
        for r, v in zip(rows, quality(client, rows)):
            r["quality"], r["artifacts"] = v, data.artifacts(r["text"])
        data.write_jsonl(root / "evasion_rubric.jsonl", rows)
        (root / "rubric_order.json").write_text(json.dumps(order))
        print(f"{len(rows)} rubric-chain rows; order: {order}")
    print(f"spend ${client.spent:.2f}")


if __name__ == "__main__":
    main()
