import json
import queue
import random
import socket
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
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


class BatchedScorer:
    # search threads submit one text each; a single GPU thread scores them in batches
    def __init__(self, batch=32):
        from score import OpenPangram

        self.model, self.batch = OpenPangram(), batch
        self.queue = queue.Queue()
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            items = [self.queue.get()]
            deadline = time.time() + 0.05
            while len(items) < self.batch and time.time() < deadline:
                try:
                    items.append(self.queue.get(timeout=max(0, deadline - time.time())))
                except queue.Empty:
                    break
            try:
                scores = self.model([t for t, _ in items], batch=self.batch)
                for (_, fut), sc in zip(items, scores):
                    fut.set_result(sc)
            except Exception as exc:
                for _, fut in items:
                    fut.set_exception(exc)

    def __call__(self, text):
        fut = Future()
        self.queue.put((text, fut))
        return fut.result()


def search(prompt, path, gen, scorer):
    # greedy QUEST-style search against OpenPangram (EditLens Llama-3B): resample the suffix of the best text so far, keep it if it scores lower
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
            score = scorer(text)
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
    print(f"[{time.strftime('%X')}] quest: {len(prompts)} prompts host={socket.gethostname()} gpu={torch.cuda.get_device_name(0)}", flush=True)
    gen, scorer = Inkling(effort=0.0), BatchedScorer()
    done = threading.Semaphore(0)

    def job(prompt):
        path = out / f"row-{prompt['row']}.jsonl"
        if finished(prompt):
            return 0
        claim = Claim(claims / f"{prompt['row']}.claim")
        if not claim.acquire():
            return 0
        try:
            n = search(prompt, path, gen, scorer)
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
