"""Score a judge's verdict as a distribution over {No, Yes} from next-token logits.

q = softmax over the two classes of logsumexp(logits of the single-token
spellings of each label word), read at the first generated position.  This is
the judge's own probability, renormalized to the two admissible answers.
"""
from __future__ import annotations

import numpy as np

from ..hf import chat_text, load_lm
from .prompts import LABEL_WORDS


def label_token_ids(tok, word: str) -> list[int]:
    ids = set()
    for v in (word, " " + word):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1:
            ids.add(enc[0])
    if not ids:
        raise ValueError(f"no single-token spelling of {word!r} for this tokenizer")
    return sorted(ids)


class JudgeScorer:
    def __init__(self, model_name: str, dtype: str = "bfloat16"):
        self.model, self.tok = load_lm(model_name, dtype)
        self.class_ids = [label_token_ids(self.tok, w) for w in LABEL_WORDS]

    def logq(self, messages: list[dict]) -> np.ndarray:
        """Return normalized log-probs, shape (2,), order (No, Yes)."""
        import torch

        text = chat_text(self.tok, messages, add_generation_prompt=True)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            logits = self.model(**enc).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        cls = torch.stack([torch.logsumexp(lp[ids], 0) for ids in self.class_ids])
        return torch.log_softmax(cls, 0).cpu().numpy().astype(np.float64)
