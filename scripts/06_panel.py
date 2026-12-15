"""Decompose, select the k-judge panel on DEV only, freeze it, then evaluate on TEST.

Outputs
  data/release/panel.json                  frozen panel (selected on dev)
  results/dev_decomposition.json           BVD terms for every judge subset, pairwise
                                           diversity, same- vs cross-family summary
  results/test_panel.json                  test agreement, k-judge vs all-judge, clustered CI
"""
import numpy as np
from _common import cfg_from, parser

from jpbvd import pipeline as P
from jpbvd.config import res as results_path, rel, write_json
from jpbvd.decomposition import bvd, family_diversity_summary, pairwise_diversity
from jpbvd.panel import compare_panels, select_panel

args = parser(__doc__).parse_args()
cfg = cfg_from(args)
judges = [j["name"] for j in cfg["judges"]]
fams = [j["family"] for j in cfg["judges"]]
resp = P.responses(cfg)
sp = P.splits(cfg)
lab = P.labels(cfg, "responses.jsonl")
if any(lab[r["item_id"]]["gold"] is None for r in resp):
    raise SystemExit("unadjudicated response labels remain")


def part(split):
    rows = [r for r in resp if sp[r["prompt_id"]] == split]
    ids = [r["item_id"] for r in rows]
    canon, draws = P.load_judgments(cfg, "facts", "response", judges, ids, need_draws=(split == "dev"))
    gold = np.array([lab[i]["gold"] for i in ids])
    ystar = np.array([lab[i]["ystar"] for i in ids], dtype=float)
    return ids, [r["prompt_id"] for r in rows], canon, draws, gold, ystar


# ---------------- dev: decomposition + selection ----------------
d_ids, d_pids, d_canon, d_draws, d_gold, d_ystar = part("dev")
full = bvd(d_draws, d_ystar)
pair = pairwise_diversity(d_draws, d_ystar)
k = cfg["panel"]["k"]
sel = select_panel(d_draws, d_canon, d_ystar, d_gold, k, cfg["panel"]["criterion"])
panel = sel["selected"]
write_json(rel(cfg, "panel.json"), {
    "members": [judges[i] for i in panel], "member_idx": panel, "k": k,
    "criterion": cfg["panel"]["criterion"], "selected_on": "dev", "config_sha256": cfg["_sha256"]})
write_json(results_path(cfg, "dev_decomposition.json"), {
    "judges": judges, "families": fams, "n_dev_items": len(d_ids),
    "n_draws": int(d_draws.shape[1]),
    "all_judges": full.as_dict(),
    "pairwise_diversity": pair.tolist(),
    "family_summary": family_diversity_summary(pair, fams),
    "panel_candidates": [{**c, "names": [judges[i] for i in c["members"]]} for c in sel["candidates"]],
    "selected": [judges[i] for i in panel],
})

# ---------------- test: frozen panel vs all judges ----------------
t_ids, t_pids, t_canon, _, t_gold, _ = part("test")
res = compare_panels(t_canon, t_gold, t_pids, small=panel, large=list(range(len(judges))),
                     n_boot=cfg["panel"]["n_boot"], seed=cfg["seed"])
res["small_panel"] = [judges[i] for i in panel]
res["large_panel"] = judges
res["single_judge_agreement_pct"] = {
    judges[i]: 100.0 * float(np.mean(np.argmax(t_canon[i], -1) == t_gold)) for i in range(len(judges))}
write_json(results_path(cfg, "test_panel.json"), res)
fs = family_diversity_summary(pair, fams)
print(f"dev BVD (all judges): {full.as_dict()['reconstructed']:.4f} = noise {full.noise:.4f} + bias {full.bias:.4f} "
      f"+ var {full.variance:.4f} - div {full.diversity:.4f}")
print(f"same-family / cross-family pairwise diversity = {fs['ratio_same_over_cross']:.3f}")
print(f"panel (dev-selected): {res['small_panel']}")
print(f"test agreement: {k}-judge {res['small_agreement_pct']:.1f}% vs {len(judges)}-judge "
      f"{res['large_agreement_pct']:.1f}%  gap {res['gap_pts']:+.1f} pts, 95% CI "
      f"[{res['gap_ci95_pts'][0]:+.1f}, {res['gap_ci95_pts'][1]:+.1f}]  "
      f"({res['judge_call_reduction_pct']:.0f}% fewer judge calls)")
