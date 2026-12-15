"""RAGTruth (Niu et al., ACL 2024): human span-level hallucination labels."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np


def _fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def _labels(x):
    lab = x.get("labels", [])
    return json.loads(lab) if isinstance(lab, str) else (lab or [])


def render_source(src) -> str:
    if isinstance(src, str):
        return src
    if isinstance(src, dict) and set(src) >= {"question", "passages"}:
        return str(src["passages"])
    return json.dumps(src, ensure_ascii=False, indent=1)


def load_ragtruth(response_url: str, source_url: str, cache_dir: Path) -> list[dict]:
    r_path = _fetch(response_url, Path(cache_dir) / "response.jsonl")
    s_path = _fetch(source_url, Path(cache_dir) / "source_info.jsonl")
    sources = {}
    with open(s_path) as f:
        for line in f:
            s = json.loads(line)
            sources[s["source_id"]] = s
    rows = []
    with open(r_path) as f:
        for line in f:
            r = json.loads(line)
            s = sources[r["source_id"]]
            spans = [{"start": int(l["start"]), "end": int(l["end"]), "label_type": l.get("label_type")}
                     for l in _labels(r)]
            context = render_source(s["source_info"])
            prompt = s["prompt"]
            if isinstance(s["source_info"], dict) and "question" in s["source_info"]:
                request = str(s["source_info"]["question"])
            elif context and context in prompt:
                request = prompt.replace(context, "").strip()
            else:
                request = prompt
            rows.append({
                "item_id": f"ragtruth-{r['id']}", "prompt_id": f"ragtruth-src-{r['source_id']}",
                "task_type": s["task_type"], "generator": r["model"], "split": r["split"],
                "quality": r.get("quality"), "user_request": request, "context_document": context,
                "full_prompt": prompt, "response": r["response"], "halluc_spans": spans,
                # human response-level label: 1 = grounded (no hallucinated span)
                "gold": int(len(spans) == 0),
            })
    return rows


def sample_responses(rows: list[dict], split: str, n: int, keep_quality, seed: int) -> list[dict]:
    pool = [r for r in rows if r["split"] == split and r["quality"] in set(keep_quality)]
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(pool), size=n, replace=False))
    return [pool[i] for i in idx]


def sentence_unsupported(sent: dict, spans: list[dict]) -> int:
    """1 if the sentence's character span overlaps any human hallucination span."""
    return int(any(s["start"] < sent["end"] and sent["start"] < s["end"] for s in spans))
