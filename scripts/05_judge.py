"""Run one judge over a dataset/level: the canonical prompt (what a deployed
panel calls) and, unless --canonical-only, R draws of D = (rubric paraphrase,
few-shot set) for the decomposition.  Resumable; saves artifacts/judgments/..."""
import zlib

import numpy as np
from _common import cfg_from, parser

from jpbvd import pipeline as P
from jpbvd.judges.prompts import build_messages, canonical_config, sample_configs

p = parser(__doc__)
p.add_argument("--judge", required=True, help="judge name from config")
p.add_argument("--dataset", default="facts", choices=P.DATASETS)
p.add_argument("--level", default="response", choices=["response", "sentence"])
p.add_argument("--split", default=None, choices=["dev", "test"], help="restrict FACTS items to one split")
p.add_argument("--canonical-only", action="store_true")
args = p.parse_args()
cfg = cfg_from(args)
jc = {j["name"]: j for j in cfg["judges"]}[args.judge]
J = cfg["judging"]

items = P.items(cfg, args.dataset, args.level)
if args.split:
    sp = P.splits(cfg)
    items = [it for it in items if sp[it["prompt_id"]] == args.split]

canon_cfg = canonical_config(args.level, J["n_shots"])
# shared D: every judge sees the same R draws; otherwise each judge gets its own stream
draw_seed = cfg["seed"] if J["share_draws_across_judges"] else zlib.crc32(f"{cfg['seed']}:{args.judge}".encode())
draw_cfgs = [] if args.canonical_only else sample_configs(args.level, J["n_draws"], J["n_shots"], draw_seed)

out = P.judgment_path(cfg, args.dataset, args.level, args.judge)
prev = dict(np.load(out)) if out.exists() else {}
if prev and (("draws" in prev) != (len(draw_cfgs) > 0)):
    raise SystemExit(f"{out} was produced with{'out' if 'draws' not in prev else ''} draws; "
                     "use the same --canonical-only setting for every run of this dataset/level")
prev_pos = {i: k for k, i in enumerate(prev.get("item_ids", np.array([])).tolist())}

from jpbvd.judges.score import JudgeScorer  # noqa: E402
scorer = JudgeScorer(jc["model"], J["dtype"])
N, R = len(items), len(draw_cfgs)
canon = np.zeros((N, 2))
draws = np.zeros((R, N, 2))
for n, it in enumerate(items):
    k = prev_pos.get(it["item_id"])
    if k is not None and (R == 0 or ("draws" in prev and prev["draws"].shape[0] == R)):
        canon[n] = prev["canon"][k]
        if R:
            draws[:, n] = prev["draws"][:, k]
        continue
    canon[n] = scorer.logq(build_messages(canon_cfg, it))
    for r, dc in enumerate(draw_cfgs):
        draws[r, n] = scorer.logq(build_messages(dc, it))
    if n % 50 == 0:
        print(f"{args.judge} {n}/{N}", flush=True)

# merge with earlier runs over other items (e.g. other split)
ids = [it["item_id"] for it in items]
seen = set(ids)
for iid, k in prev_pos.items():
    if iid not in seen:
        ids.append(iid)
        canon = np.concatenate([canon, prev["canon"][k][None]])
        if R:
            draws = np.concatenate([draws, prev["draws"][:, k][:, None]], axis=1)
save = {"item_ids": np.array(ids), "canon": canon, "judge": np.array(jc["model"]),
        "canonical_config": np.array(str(canon_cfg.as_dict()))}
if R:
    save["draws"] = draws
    save["draw_configs"] = np.array([str(d.as_dict()) for d in draw_cfgs])
np.savez(out, **save)
print(f"saved {out} ({len(ids)} items, {R} draws)")
