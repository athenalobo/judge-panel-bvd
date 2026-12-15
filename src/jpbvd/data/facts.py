"""FACTS Grounding public examples (google/FACTS-grounding-public, CC-BY-4.0)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_facts(hf_repo: str, file: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=hf_repo, filename=file, repo_type="dataset")
    df = pd.read_csv(path)
    expected = {"system_instruction", "user_request", "context_document", "full_prompt"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"FACTS file is missing columns {missing}")
    df = df.reset_index(drop=True)
    df.insert(0, "prompt_id", [f"facts-{i:04d}" for i in range(len(df))])  # row index in the CSV
    return df


def sample_prompts(df: pd.DataFrame, n: int, max_context_words: int, seed: int) -> pd.DataFrame:
    """Filter by context length, then sample n prompts without replacement."""
    words = df["context_document"].fillna("").str.split().str.len()
    eligible = df[words <= max_context_words].reset_index(drop=True)
    if len(eligible) < n:
        raise ValueError(f"only {len(eligible)} prompts have <= {max_context_words} context words")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(eligible), size=n, replace=False))
    return eligible.iloc[idx].reset_index(drop=True)
