"""Prompt-disjoint dev/test split (by prompt, so all 4 responses to a prompt share a half)."""
from _common import cfg_from, parser

from jpbvd.config import read_jsonl, rel, write_json
from jpbvd.splits import prompt_disjoint_split

args = parser(__doc__).parse_args()
cfg = cfg_from(args)
resp = read_jsonl(rel(cfg, "responses.jsonl"))
split = prompt_disjoint_split([r["prompt_id"] for r in resp], cfg["split"]["dev_frac"], cfg["seed"])
n = {s: sum(split[r["prompt_id"]] == s for r in resp) for s in ("dev", "test")}
write_json(rel(cfg, "splits.json"), {"seed": cfg["seed"], "prompt_split": split,
                                    "n_prompts": {s: sum(v == s for v in split.values()) for s in ("dev", "test")},
                                    "n_responses": n})
print(n)
