from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf


@dataclass
class Config:
    sources: list = field(default_factory=lambda: [
        "/nlp/scr/dhei/pangram/results/tinker-alpaca-1m/shard-*/outputs/row-*.jsonl",
        "/nlp/scr/dhei/pangram/results/tinker-alpaca-128/outputs/row-*.jsonl",
    ])
    root: str = "/nlp/scr/dhei/pangram-rubrics/data/pilot"
    seed: int = 0
    prompts: int = 500
    test_prompts: int = 100
    texts_per_prompt: int = 10
    budget_usd: float = 40.0
    workers: int = 64
    # proposal
    propose_batches: int = 25
    pairs_per_batch: int = 8
    propose_gap: float = 0.5
    max_features: int = 50
    label_chunk: int = 17
    # residual round
    residual_batches: int = 6
    residual_gap: float = 0.3
    residual_new_features: int = 15
    # judge
    judge_pairs: int = 500
    judge_gap: float = 0.3
    rubric_features: int = 12
    # causal edits
    edit_features: int = 10
    edits_per_direction: int = 50
    control_edits: int = 100
    step: str = "all"

    @property
    def path(self):
        return Path(self.root)


def load():
    cfg = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.from_cli())
    cfg = OmegaConf.to_object(cfg)
    cfg.path.mkdir(parents=True, exist_ok=True)
    return cfg
