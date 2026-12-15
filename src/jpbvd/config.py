from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = ROOT / "configs/default.yaml") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    cfg["_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return cfg


def art(cfg: dict, *parts: str) -> Path:
    p = ROOT / cfg["artifacts_dir"]
    p = p.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def rel(cfg: dict, *parts: str) -> Path:
    p = (ROOT / cfg["release_dir"]).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def res(cfg: dict, name: str) -> Path:
    p = ROOT / cfg.get("results_dir", "results") / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)
