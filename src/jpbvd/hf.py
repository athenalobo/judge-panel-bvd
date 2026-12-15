"""Thin Hugging Face helpers (imported lazily so the core library has no torch dependency)."""
from __future__ import annotations


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_lm(name: str, dtype: str = "bfloat16"):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    kw = {dtype_kw: getattr(torch, dtype), "device_map": "auto" if device() == "cuda" else None}
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **kw)
    except (ValueError, KeyError):
        # Gemma 3 >=4B checkpoints are image-text-to-text; their text path is used as-is.
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(name, **kw)
    if kw["device_map"] is None:
        model.to(device())
    model.eval()
    return model, tok


def chat_text(tok, messages, add_generation_prompt=True) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
