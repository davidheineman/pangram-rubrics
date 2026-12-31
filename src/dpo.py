import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import chz
import tinker
from omegaconf import OmegaConf
from rich import print as rprint
from tinker_cookbook import checkpoint_utils
from tinker_cookbook.preference import train_dpo
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.supervised.types import ChatDatasetBuilder, ChatDatasetBuilderCommonConfig, SupervisedDataset

from data import read_jsonl, write_jsonl
from generate import MODEL, SYSTEM, Inkling, user_prompt
from quest import ok

EFFORT = 0.0  # same thinking-effort setting as generation


@dataclass
class Config:
    root: str = "/nlp/scr/dhei/pangram-rubrics/data/v2"
    pairs_per_prompt: int = 4
    min_gap: float = 0.2
    batch_size: int = 8
    epochs: int = 3
    learning_rate: float = 1e-5
    beta: float = 0.1
    rank: int = 16


def instruction_of(prompt):
    return prompt["instruction"] + (f"\nInput: {prompt['input']}" if prompt.get("input") else "")


def messages(instruction):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(instruction)}]


def build_pairs(root, k, min_gap):
    # chosen: the k lowest-RoBERTa texts from a prompt's search; rejected: that prompt's first sample
    pairs = []
    for path in sorted((root / "quest").glob("row-*.jsonl")):
        rows = read_jsonl(path)
        prompt = rows[0]["prompt"]
        if prompt["split"] != "train":
            continue
        scored = [r for r in rows if r["event"] == "scored"]
        if not scored:
            continue
        first = scored[0]
        better = sorted((r for r in scored if r["result"]["score"] <= first["result"]["score"] - min_gap),
                        key=lambda r: r["result"]["score"])[:k]
        for r in better:
            pairs.append({"row": prompt["row"], "instruction": instruction_of(prompt), "chosen": r["text"],
                          "rejected": first["text"], "chosen_score": r["result"]["score"],
                          "rejected_score": first["result"]["score"]})
    return pairs


class PairBatches(SupervisedDataset):
    def __init__(self, pairs, batch_size):
        self.pairs, self.batch_size = pairs, batch_size
        self.indices = list(range(len(pairs)))

    def __len__(self):
        return (len(self.pairs) + self.batch_size - 1) // self.batch_size

    def set_epoch(self, seed):
        self.indices = list(range(len(self.pairs)))
        random.Random(seed).shuffle(self.indices)

    def get_batch(self, index):
        start = index * self.batch_size
        return [d for i in self.indices[start:start + self.batch_size] for d in self.pairs[i]]


@chz.chz
class PairBuilder(ChatDatasetBuilder):
    pairs_path: str

    def __call__(self):
        out = []
        for pair in read_jsonl(Path(self.pairs_path)):
            datums = []
            for label in ("chosen", "rejected"):  # cookbook DPO expects chosen/rejected interleaved
                msgs = messages(pair["instruction"]) + [{"role": "assistant", "content": pair[label]}]
                tokens, weights = self.renderer.build_supervised_example(msgs, effort=EFFORT)
                datums.append(datum_from_model_input_weights(tokens, weights, reduction="none"))
            out.append(datums)
        return PairBatches(out, self.common_config.batch_size), None


def sample_eval(sampler_path, root, out_path):
    gen = Inkling(effort=EFFORT)
    client = tinker.ServiceClient().create_sampling_client(model_path=sampler_path)
    params = tinker.SamplingParams(max_tokens=450, temperature=1.0, stop=[gen.end])
    prompts = [p for p in json.loads((root / "prompts.json").read_text()) if p["split"] == "eval"]
    futures = []
    for p in prompts:
        ids = gen.prompt_ids(instruction_of(p)) + [gen.assistant, gen.text]
        futures.append((p, ids, [client.sample(tinker.ModelInput.from_ints(ids), num_samples=6, sampling_params=params)]))
    rows = []
    for p, ids, fs in futures:
        seqs = fs[0].result().sequences
        sampled = 0
        text = None
        for s in seqs:
            sampled += len(s.tokens)
            t = " ".join(gen.tok.decode(s.tokens, skip_special_tokens=True).split())
            if s.stop_reason == "stop" and ok(t):
                text = t
                break
        used = seqs.index(s) + 1
        rows.append({"row": p["row"], "text": text, "usage": {"prefill": len(ids) * used, "cached": 0, "sample": sampled}})
    write_jsonl(out_path, rows)
    rprint(f"[green]DPO samples[/green]: {sum(r['text'] is not None for r in rows)}/{len(rows)} valid")


def sample_raw(sampler_path, root, out_path):
    # one sample per prompt with no validity filter beyond finishing, to see what the trained policy actually writes
    gen = Inkling(effort=EFFORT)
    client = tinker.ServiceClient().create_sampling_client(model_path=sampler_path)
    params = tinker.SamplingParams(max_tokens=450, temperature=1.0, stop=[gen.end])
    prompts = [p for p in json.loads((root / "prompts.json").read_text()) if p["split"] == "eval"]
    jobs = []
    for p in prompts:
        ids = gen.prompt_ids(instruction_of(p)) + [gen.assistant, gen.text]
        jobs.append((p, ids, client.sample(tinker.ModelInput.from_ints(ids), num_samples=1, sampling_params=params)))
    rows = []
    for p, ids, f in jobs:
        s = f.result().sequences[0]
        text = " ".join(gen.tok.decode(s.tokens, skip_special_tokens=True).split()) if s.stop_reason == "stop" else None
        rows.append({"row": p["row"], "text": text, "usage": {"prefill": len(ids), "cached": 0, "sample": len(s.tokens)}})
    write_jsonl(out_path, rows)


def main(cfg):
    os.environ.setdefault("WANDB_ENTITY", "david-heineman")
    os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
    root = Path(cfg.root)
    out = root / "dpo"
    out.mkdir(exist_ok=True)
    pairs_path = out / "pairs.jsonl"
    if not pairs_path.exists():
        write_jsonl(pairs_path, build_pairs(root, cfg.pairs_per_prompt, cfg.min_gap))
    pairs = read_jsonl(pairs_path)
    rprint(f"{len(pairs)} pairs from {len({p['row'] for p in pairs})} train prompts")
    builder = PairBuilder(
        pairs_path=str(pairs_path),
        common_config=ChatDatasetBuilderCommonConfig(model_name_for_tokenizer=MODEL, renderer_name="tml_v0",
                                                     max_length=2048, batch_size=cfg.batch_size),
    )
    run_dir = str(out / "train")
    final = checkpoint_utils.get_last_checkpoint(run_dir, required_key="sampler_path")
    if final is None or final.name != "final":
        train_dpo.main(train_dpo.Config(
            log_path=run_dir, model_name=MODEL, renderer_name="tml_v0", dataset_builder=builder,
            recipe_name="recipe_preference_dpo", session_name="pangram-rubrics-dpo", lora_rank=cfg.rank,
            num_epochs=cfg.epochs, learning_rate=cfg.learning_rate, lr_schedule="constant", dpo_beta=cfg.beta,
            eval_every=0, infrequent_eval_every=0, save_every=0, evaluator_builders=[], infrequent_evaluator_builders=[],
            wandb_project="pangram-rubrics", wandb_name=root.name + "-dpo",
        ))
        final = checkpoint_utils.get_last_checkpoint(run_dir, required_key="sampler_path")
    # one-time cost estimate: per epoch, a forward/backward pass ($0.75/M) and a reference forward pass ($0.15/M)
    gen = Inkling(effort=EFFORT)
    tokens = sum(len(gen.prompt_ids(p["instruction"])) + len(gen.tok.encode(p[k], add_special_tokens=False)) + 3
                 for p in pairs for k in ("chosen", "rejected"))
    train_usd = cfg.epochs * tokens * (0.75 + 0.15) / 1e6
    (out / "final.json").write_text(json.dumps({"sampler_path": final.sampler_path, "train_tokens_per_epoch": tokens,
                                                "epochs": cfg.epochs, "train_usd_estimate": train_usd, "pairs": len(pairs)}))
    if not (out / "samples.jsonl").exists():
        sample_eval(final.sampler_path, root, out / "samples.jsonl")
    if not (out / "samples_raw.jsonl").exists():
        sample_raw(final.sampler_path, root, out / "samples_raw.jsonl")


if __name__ == "__main__":
    main(OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.from_cli())))
