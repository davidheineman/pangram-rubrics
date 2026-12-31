import json
import random
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from data import artifacts
from generate import LENGTH, Inkling
from score import Claim, clean, summarize

ROUNDS = {"train": 50, "eval": 100}  # scored candidates per prompt, including the first sample
WINDOW = (130, 210)  # accepted word counts; the prompt asks for 145-190
MAX_ATTEMPTS = 250


def ok(text):
    return text is not None and WINDOW[0] <= len(text.split()) <= WINDOW[1] and not artifacts(text)


class Roberta:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from score import ROBERTA

        name, rev = ROBERTA
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name, revision=rev)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, revision=rev, use_safetensors=True).eval().to(self.device)
        self.lock = threading.Lock()

    @torch.inference_mode()
    def __call__(self, text):
        with self.lock:
            x = self.tok([clean(text)], return_tensors="pt", truncation=True, max_length=512).to(self.device)
            return float(summarize(self.model(**x).logits.float().softmax(-1).cpu())[0])


def search(prompt, path, gen, roberta):
    # greedy QUEST-style search against RoBERTa: resample the suffix of the best text so far, keep it if it scores lower
    rows = [json.loads(line) for line in path.open()] if path.exists() else []
    if not rows:
        rows = [{"event": "config", "prompt": prompt, "rounds": ROUNDS[prompt["split"]], "window": WINDOW, "effort": gen.effort,
                 "model": gen.model, "length": vars(LENGTH)}]
        path.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n")
    scored = [r for r in rows if r["event"] == "scored"]
    attempts = sum(r["event"] in ("scored", "skipped") for r in rows)
    best = min(scored, key=lambda r: r["result"]["score"]) if scored else None
    seen = {r["text"] for r in scored}
    instruction = prompt["instruction"] + (f"\nInput: {prompt['input']}" if prompt.get("input") else "")
    with path.open("a") as log:
        while len(scored) < ROUNDS[prompt["split"]] and attempts < MAX_ATTEMPTS:
            attempts += 1
            prefix = ""
            if best:
                words = best["text"].split()
                cut = random.Random(f"{prompt['row']}:{attempts}").randint(1, min(len(words) - 1, LENGTH.target - 15))
                prefix = " ".join(words[:cut])
            text, usage = gen.answer(instruction, prefix=prefix)
            if not ok(text) or text in seen:
                log.write(json.dumps({"event": "skipped", "attempt": attempts, "usage": usage,
                                      "reason": "unfinished" if text is None else "invalid or duplicate"}) + "\n")
                continue
            score = roberta(text)
            keep = best is None or score < best["result"]["score"]
            row = {"event": "scored", "attempt": attempts, "scan": len(scored) + 1, "prefix_words": len(prefix.split()),
                   "text": text, "words": len(text.split()), "result": {"score": score}, "accepted": keep, "usage": usage}
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            scored.append(row)
            seen.add(text)
            if keep:
                best = row
    return len(scored)


def main(prompts_path: Path, out: Path, workers: int):
    prompts = json.loads(prompts_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    claims = out.parent / f"claims-{out.name}"
    claims.mkdir(exist_ok=True)
    print(f"[{time.strftime('%X')}] quest: {len(prompts)} prompts host={socket.gethostname()} gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}", flush=True)
    gen, roberta = Inkling(effort=0.0), Roberta()
    done = threading.Semaphore(0)

    def job(prompt):
        path = out / f"row-{prompt['row']}.jsonl"
        if finished(prompt):
            return 0
        claim = Claim(claims / f"{prompt['row']}.claim")
        if not claim.acquire():
            return 0
        try:
            n = search(prompt, path, gen, roberta)
            done.release()
            return n
        finally:
            claim.release()

    start = time.time()

    def finished(p):
        path = out / f"row-{p['row']}.jsonl"
        if not path.exists():
            return False
        rows = path.read_text().count('"event": "scored"'), path.read_text().count('"event": "skipped"')
        return rows[0] >= ROUNDS[p["split"]] or sum(rows) >= MAX_ATTEMPTS

    for sweep in range(20):  # repeat passes so prompts behind stale claims get picked up later
        todo = [p for p in prompts if not finished(p)]
        print(f"[{time.strftime('%X')}] pass {sweep}: {len(todo)} prompts left, {time.time() - start:.0f}s, cost ${gen.cost():.2f}", flush=True)
        if not todo:
            break
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(job, todo))
        time.sleep(30)
    print(f"[{time.strftime('%X')}] exiting; cost ${gen.cost():.2f}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
