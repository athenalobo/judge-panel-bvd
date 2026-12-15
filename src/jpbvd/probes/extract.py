"""Residual-stream features and the token log-prob baseline from one forward pass.

For each response we run the probe model (Gemma 3 4B) on the chat-formatted
prompt with the response as the model turn.  For every sentence we keep

* the residual stream (``hidden_states[l]``, the output of decoder layer l)
  at the sentence's last token, for each candidate layer, and
* the mean token log-probability of the sentence's tokens under the model.

Sentence tokens are those whose character span overlaps the sentence span.
"""
from __future__ import annotations

import numpy as np

from ..hf import chat_text


def sentence_token_spans(offsets, char_start: int, char_end: int) -> list[int]:
    """Indices of tokens whose [s, e) character span overlaps [char_start, char_end)."""
    return [i for i, (s, e) in enumerate(offsets) if e > s and s < char_end and char_start < e]


def build_text(tok, user_prompt: str, response: str) -> tuple[str, int]:
    """Full chat text and the character offset where the response starts."""
    prefix = chat_text(tok, [{"role": "user", "content": user_prompt}], add_generation_prompt=True)
    return prefix + response, len(prefix)


def extract(model, tok, user_prompt: str, response: str, sentences: list[dict],
            layers: list[int]) -> dict:
    import torch

    text, off = build_text(tok, user_prompt, response)
    enc = tok(text, return_tensors="pt", add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    ids = enc["input_ids"].to(model.device)
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=enc["attention_mask"].to(model.device),
                    output_hidden_states=True)
    hs = out.hidden_states
    n_layers = len(hs) - 1
    if max(layers) >= n_layers:
        # hidden_states[n_layers] has the final norm applied in HF; keep to true residuals
        raise ValueError(f"layers must be < {n_layers}")
    logp = torch.log_softmax(out.logits[0].float(), -1)
    tok_lp = torch.full((ids.shape[1],), float("nan"), device=logp.device)
    tok_lp[1:] = logp[:-1].gather(1, ids[0, 1:, None])[:, 0]

    feats, meanlp, keep = [], [], []
    for j, s in enumerate(sentences):
        span = sentence_token_spans(offsets, off + s["start"], off + s["end"])
        span = [t for t in span if t > 0]
        if not span:
            continue
        last = span[-1]
        feats.append(np.stack([hs[l][0, last].float().cpu().numpy() for l in layers]))
        meanlp.append(float(tok_lp[span].mean().cpu()))
        keep.append(j)
    d = hs[0].shape[-1]
    return {"features": np.asarray(feats, dtype=np.float32).reshape(len(keep), len(layers), d),
            "mean_logprob": np.asarray(meanlp, dtype=np.float64), "kept": keep}
