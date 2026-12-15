"""Shared loaders for the numbered scripts.  Released files live in
``data/release``; large intermediates (judge log-probs, activations) in
``artifacts``."""
from __future__ import annotations

import json

import numpy as np

from .config import art, read_jsonl, rel

DATASETS = ("facts", "ragtruth")


def responses(cfg, dataset: str = "facts") -> list[dict]:
    name = {"facts": "responses.jsonl", "ragtruth": "ragtruth_sample.jsonl"}[dataset]
    return read_jsonl(rel(cfg, name))


def sentences(cfg, dataset: str = "facts") -> list[dict]:
    name = {"facts": "sentences.jsonl", "ragtruth": "ragtruth_sentences.jsonl"}[dataset]
    return read_jsonl(rel(cfg, name))


def splits(cfg) -> dict:
    with open(rel(cfg, "splits.json")) as f:
        return json.load(f)["prompt_split"]


def items(cfg, dataset: str, level: str) -> list[dict]:
    """Judge inputs.  Sentence items carry the full response plus the sentence."""
    resp = responses(cfg, dataset)
    if level == "response":
        return resp
    by_id = {r["item_id"]: r for r in resp}
    out = []
    for s in sentences(cfg, dataset):
        r = by_id[s["item_id"]]
        out.append({**r, "item_id": s["sentence_id"], "response_id": r["item_id"],
                    "sentence": s["text"]})
    return out


def judgment_path(cfg, dataset: str, level: str, judge: str):
    return art(cfg, "judgments", f"{dataset}_{level}", f"{judge}.npz")


def load_judgments(cfg, dataset: str, level: str, judge_names: list[str], item_ids: list[str],
                   need_draws: bool = True):
    """Stack judges' log-probs for the given items.
    Returns canon (M, N, 2) and draws (M, R, N, 2) or None."""
    canon, draws = [], []
    for j in judge_names:
        z = np.load(judgment_path(cfg, dataset, level, j), allow_pickle=False)
        pos = {iid: k for k, iid in enumerate(z["item_ids"].tolist())}
        missing = [i for i in item_ids if i not in pos]
        if missing:
            raise KeyError(f"judge {j} has no {level} judgment for {len(missing)} items, e.g. {missing[0]}")
        idx = np.array([pos[i] for i in item_ids])
        canon.append(z["canon"][idx])
        if need_draws:
            if "draws" not in z.files:
                raise KeyError(f"judge {j}: draws were not computed for {dataset}/{level}")
            draws.append(z["draws"][:, idx])
    return np.stack(canon), (np.stack(draws) if need_draws else None)


def labels(cfg, name: str) -> dict:
    """Final human labels, keyed by item_id."""
    return {r["item_id"]: r for r in read_jsonl(rel(cfg, "labels", name))}
