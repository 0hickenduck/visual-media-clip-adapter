"""Shared configuration, reproducibility, and metric helpers."""
from __future__ import annotations
import json, random, time
from pathlib import Path
import numpy as np
import torch
import yaml

def load_config(path: str | Path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["paths"]["artifact_root"])
    for name in ("features", "splits", "checkpoints", "logs", "results", "figures", "galleries"):
        (root / name).mkdir(parents=True, exist_ok=True)
    Path(cfg["paths"]["data_root"]).mkdir(parents=True, exist_ok=True)
    return cfg

def artifact(cfg, *parts):
    return Path(cfg["paths"]["artifact_root"]).joinpath(*parts)

def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def accuracy(logits: torch.Tensor, labels: torch.Tensor, topk=(1, 5)):
    maxk = max(topk); pred = logits.topk(maxk, dim=1).indices
    return {k: (pred[:, :k] == labels[:, None]).any(1).float().mean().item() for k in topk}

def parameter_count(module): return sum(p.numel() for p in module.parameters() if p.requires_grad)
def now(): return time.perf_counter()
def json_dump(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f: json.dump(data, f, indent=2)
