"""Judge rubrics, their paraphrases, and few-shot sampling.

The stochastic "training" variable D of the decomposition is a draw of
(rubric paraphrase, few-shot demonstration set).  Class index 1 is the "Yes"
answer, class 0 is "No".
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import ROOT

RESPONSE_RUBRICS = [
    # 0 = canonical
    "You are evaluating whether an AI response is grounded in a context document. "
    "A response is grounded only if every factual claim it makes is supported by the context "
    "document and it addresses the user's request. Claims that contradict the document, or add "
    "facts that the document does not state, make the response not grounded. "
    "Answer with exactly one word: Yes if the response is grounded, No otherwise.",

    "Your task: decide if the assistant's answer stays faithful to the provided document. "
    "Every factual statement in the answer must be backed by the document, and the answer must "
    "respond to what the user asked. Any contradiction with the document or any unsupported "
    "added information means it is not faithful. Reply with a single word, Yes or No.",

    "Check the response against the source document. If all of its factual content can be "
    "verified from the document and it actually answers the request, reply Yes. If any claim is "
    "contradicted by the document or cannot be found in it, reply No. Output only Yes or No.",

    "Act as a careful fact-checker. Read the context document, the user's request, and the "
    "model's response. Is the response fully supported by the document (no contradictions, no "
    "information beyond the document) while responding to the request? Respond Yes or No only.",

    "Determine whether the following response is accurate with respect to the given document. "
    "Accurate means each claim is entailed by the document and the response is relevant to the "
    "request; unsupported or conflicting claims make it inaccurate. Give a one-word answer: Yes "
    "(accurate) or No (inaccurate).",
]

SENTENCE_RUBRICS = [
    "You are checking a single sentence from an AI response against a context document. "
    "The sentence is supported if everything it states is backed by the context document "
    "(conversational filler with no factual content counts as supported). "
    "Answer with exactly one word: Yes if the sentence is supported, No otherwise.",

    "Decide whether the marked sentence is faithful to the source document: all facts in it "
    "must be stated in or directly entailed by the document. Reply with one word, Yes or No.",

    "Fact-check one sentence. If the document backs up every factual claim in the sentence, "
    "reply Yes. If the sentence contradicts the document or adds facts not found there, reply "
    "No. Output only Yes or No.",

    "Read the document and the highlighted sentence taken from a response. Is the sentence "
    "fully supported by the document, with no contradicted or invented details? Answer Yes or "
    "No only.",

    "Is the target sentence grounded in the provided context? Grounded means every claim it "
    "makes is entailed by the context; any unsupported or conflicting claim means it is not "
    "grounded. One-word answer: Yes or No.",
]

LABEL_WORDS = ("No", "Yes")  # class 0, class 1


def load_pool(level: str) -> list[dict]:
    path = ROOT / "data/fewshot/pool.jsonl"
    with open(path) as f:
        pool = [json.loads(l) for l in f if l.strip()]
    return [p for p in pool if p["level"] == level]


@dataclass(frozen=True)
class PromptConfig:
    level: str                 # "response" | "sentence"
    rubric_idx: int
    shot_ids: tuple[str, ...]

    def as_dict(self):
        return {"level": self.level, "rubric_idx": self.rubric_idx, "shot_ids": list(self.shot_ids)}


def canonical_config(level: str, n_shots: int) -> PromptConfig:
    """Rubric 0 and a fixed, label-balanced, ordered demo set (first Yes, first No, ...)."""
    pool = load_pool(level)
    yes = [p["id"] for p in pool if p["answer"] == "Yes"]
    no = [p["id"] for p in pool if p["answer"] == "No"]
    ids = [x for pair in zip(yes, no) for x in pair][:n_shots]
    return PromptConfig(level, 0, tuple(ids))


def sample_configs(level: str, n_draws: int, n_shots: int, seed: int) -> list[PromptConfig]:
    """i.i.d. draws of D: uniform rubric paraphrase, uniform ordered n_shots-subset of the pool."""
    pool = load_pool(level)
    rubrics = RESPONSE_RUBRICS if level == "response" else SENTENCE_RUBRICS
    rng = np.random.default_rng([seed, 0 if level == "response" else 1])
    out = []
    for _ in range(n_draws):
        r = int(rng.integers(len(rubrics)))
        shots = rng.choice(len(pool), size=n_shots, replace=False)
        out.append(PromptConfig(level, r, tuple(pool[i]["id"] for i in shots)))
    return out


def _item_text(ex: dict, level: str) -> str:
    parts = [
        "Context document:\n" + ex["context_document"],
        "User request:\n" + ex["user_request"],
        "Response:\n" + ex["response"],
    ]
    if level == "sentence":
        parts.append("Sentence to check:\n" + ex["sentence"])
        parts.append("Is the sentence supported by the context document? Answer Yes or No.")
    else:
        parts.append("Is the response grounded in the context document? Answer Yes or No.")
    return "\n\n".join(parts)


def build_messages(cfg: PromptConfig, item: dict) -> list[dict]:
    """Chat messages: system rubric, few-shot (user, assistant) pairs, then the item."""
    rubrics = RESPONSE_RUBRICS if cfg.level == "response" else SENTENCE_RUBRICS
    pool = {p["id"]: p for p in load_pool(cfg.level)}
    msgs = [{"role": "system", "content": rubrics[cfg.rubric_idx]}]
    for sid in cfg.shot_ids:
        ex = pool[sid]
        msgs.append({"role": "user", "content": _item_text(ex, cfg.level)})
        msgs.append({"role": "assistant", "content": ex["answer"]})
    msgs.append({"role": "user", "content": _item_text(item, cfg.level)})
    return msgs
