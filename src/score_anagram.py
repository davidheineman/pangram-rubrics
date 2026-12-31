import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

from data import read_jsonl, write_jsonl
from score import SHARD, Claim

MODEL = os.environ.get("ANAGRAM_MODEL", "anagram-0.8b")


class Anagram:
    def __init__(self, device):
        from anagram.detector.checkpoints import load_model

        self.model = load_model(MODEL, device=device)

    def __call__(self, text):
        from anagram.attribution import document_attribution
        from anagram.detector.decode import _unary
        from anagram.detector.inference import Preprocessor, decisions, tokenize

        _, parts = tokenize(text, self.model.tokenizer, Preprocessor())
        counts, soft, n = np.zeros(3, np.int64), 0.0, 0
        for part in parts:
            features = self.model.features(part.ids)
            counts += np.bincount(decisions(part, features, self.model.crf), minlength=3)
            # continuous analogue of ai_share: mean token P(AG) + 0.5 P(AA) from the CRF unaries
            u = _unary(features[0], self.model.crf)
            p = np.exp(u - u.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            soft += float((p[:, 2] + 0.5 * p[:, 1]).sum())
            n += len(p)
        _, share, verdict = document_attribution(counts)
        return {"anagram": soft / n if n else None, "anagram_share": share, "anagram_verdict": verdict}


def main(name: str, root: Path):
    rows = read_jsonl(root / f"{name}.jsonl")
    out_dir, claims = root / f"scores-anagram-{name}", root / f"claims-anagram-{name}"
    out_dir.mkdir(exist_ok=True)
    claims.mkdir(exist_ok=True)
    shards = [rows[i:i + SHARD] for i in range(0, len(rows), SHARD)]
    if not torch.cuda.is_available():
        sys.exit(f"no usable GPU on {socket.gethostname()}; exiting so a CPU fallback does not hold claims")
    device = "cuda"
    print(f"[{time.strftime('%X')}] anagram {name}: {len(rows)} texts, {len(shards)} shards, "
          f"host={socket.gethostname()} device={device}", flush=True)
    model = None
    for k, shard in enumerate(shards):
        out = out_dir / f"shard-{k:04d}.jsonl"
        if out.exists():
            continue
        claim = Claim(claims / f"{k:04d}.claim")
        if not claim.acquire():
            continue
        try:
            if out.exists():
                continue
            if model is None:
                model = Anagram(device)
                print(f"[{time.strftime('%X')}] models loaded", flush=True)
            start = time.time()
            write_jsonl(out, [{"id": r["id"], **model(r["text"])} for r in shard])
            print(f"[{time.strftime('%X')}] shard {k} done in {time.time() - start:.0f}s", flush=True)
        finally:
            claim.release()
    print(f"[{time.strftime('%X')}] exiting", flush=True)


if __name__ == "__main__":
    for task in sys.argv[1].split(","):
        main(task, Path(sys.argv[2]))
