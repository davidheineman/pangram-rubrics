import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import emoji
import torch

from data import read_jsonl, write_jsonl

ROBERTA = ("pangram/editlens_roberta-large", "f93e1ace74528cfb48f337ab2fe946fb71a728cb")
LLAMA = ("pangram/editlens_Llama-3.2-3B", "meta-llama/Llama-3.2-3B")
SHARD = 250
STALE = 300


def clean(text):
    # matches EditLens preprocess.clean_text for a single paragraph
    text = emoji.demojize(text)
    if "</think>" in text:
        text = text.split("</think>")[1]
    return " ".join(text.lower().split())


def summarize(probs):
    last = probs.shape[-1] - 1
    return (probs * torch.arange(last + 1)).sum(-1) / last


class NormedLinear(torch.nn.Module):
    def __init__(self, hidden_size, num_labels, device=None, dtype=None):
        super().__init__()
        self.norm = torch.nn.LayerNorm(hidden_size, device=device, dtype=dtype)
        self.linear = torch.nn.Linear(hidden_size, num_labels, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.linear(self.norm(x))


class Scorers:
    def __init__(self):
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open

        self.device = "cuda"
        name, rev = ROBERTA
        self.rtok = AutoTokenizer.from_pretrained(name, revision=rev)
        self.rmodel = AutoModelForSequenceClassification.from_pretrained(
            name, revision=rev, use_safetensors=True).eval().to(self.device)

        adapter, base = LLAMA
        with safe_open(hf_hub_download(adapter, "adapter_model.safetensors"), framework="pt") as f:
            buckets = next(f.get_tensor(k).shape[0] for k in f.keys() if "score" in k and "linear.weight" in k)
        self.ltok = AutoTokenizer.from_pretrained(base)
        self.ltok.pad_token = self.ltok.eos_token
        self.ltok.padding_side = "left"
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForSequenceClassification.from_pretrained(
            base, num_labels=buckets, quantization_config=quant, device_map={"": 0}, torch_dtype=torch.bfloat16)
        model.config.pad_token_id = self.ltok.pad_token_id
        model.score = NormedLinear(model.config.hidden_size, buckets, device=next(model.parameters()).device,
                                   dtype=torch.bfloat16)
        self.lmodel = PeftModel.from_pretrained(model, adapter).eval()

    @torch.inference_mode()
    def run(self, texts, batch=16):
        texts = [clean(t) for t in texts]
        out = {"roberta": [], "llama": []}
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            x = self.rtok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
            out["roberta"] += summarize(self.rmodel(**x).logits.float().softmax(-1).cpu()).tolist()
            x = self.ltok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(self.device)
            out["llama"] += summarize(self.lmodel(**x).logits.float().softmax(-1).cpu()).tolist()
        return out


scorers = None


class Claim:
    def __init__(self, path: Path):
        self.path = path
        self.stop = threading.Event()

    def acquire(self):
        tag = f"{os.environ.get('SLURM_JOB_ID', 'local')}@{socket.gethostname()}"
        if self.path.exists() and time.time() - self.path.stat().st_mtime > STALE:
            try:
                self.path.rename(self.path.with_suffix(f".stale-{time.time():.0f}"))
            except FileNotFoundError:
                pass
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.write(fd, tag.encode())
        os.close(fd)
        threading.Thread(target=self.beat, daemon=True).start()
        return True

    def beat(self):
        while not self.stop.wait(60):
            self.path.touch()

    def release(self):
        self.stop.set()
        self.path.unlink(missing_ok=True)


def main(name: str, root: Path):
    rows = read_jsonl(root / f"{name}.jsonl")
    out_dir, claims = root / f"scores-{name}", root / f"claims-{name}"
    out_dir.mkdir(exist_ok=True)
    claims.mkdir(exist_ok=True)
    shards = [rows[i:i + SHARD] for i in range(0, len(rows), SHARD)]
    print(f"[{time.strftime('%X')}] {name}: {len(rows)} texts, {len(shards)} shards, "
          f"host={socket.gethostname()} gpu={torch.cuda.get_device_name(0)}", flush=True)
    global scorers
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
            if scorers is None:
                scorers = Scorers()
                print(f"[{time.strftime('%X')}] models loaded", flush=True)
            start = time.time()
            s = scorers.run([r["text"] for r in shard])
            write_jsonl(out, [{"id": r["id"], "roberta": a, "llama": b}
                              for r, a, b in zip(shard, s["roberta"], s["llama"])])
            print(f"[{time.strftime('%X')}] shard {k} done in {time.time() - start:.0f}s", flush=True)
        finally:
            claim.release()
    remaining = sum(not (out_dir / f"shard-{k:04d}.jsonl").exists() for k in range(len(shards)))
    print(f"[{time.strftime('%X')}] exiting; {remaining} shards not done (claimed elsewhere or pending)", flush=True)


if __name__ == "__main__":
    for task in sys.argv[1].split(","):
        main(task, Path(sys.argv[2]))
