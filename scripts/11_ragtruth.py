"""Out-of-domain transfer to RAGTruth with the panel and probe threshold FROZEN.
`prepare`: sample responses and segment sentences (labels from human spans).
`evaluate`: needs 05_judge.py --dataset ragtruth --canonical-only for all judges
and 09_extract.py --dataset ragtruth."""
import json

import numpy as np
from _common import cfg_from, parser

from jpbvd import pipeline as P
from jpbvd.config import res as results_path, art, rel, write_json, write_jsonl
from jpbvd.data.ragtruth import load_ragtruth, sample_responses, sentence_unsupported
from jpbvd.metrics import auroc
from jpbvd.panel import compare_panels
from jpbvd.probes.train import apply_gate
from jpbvd.sentences import split_sentences

p = parser(__doc__)
p.add_argument("action", choices=["prepare", "evaluate"])
args = p.parse_args()
cfg = cfg_from(args)
rc = cfg["ragtruth"]

if args.action == "prepare":
    rows = load_ragtruth(rc["response_url"], rc["source_url"], art(cfg, "ragtruth_raw", "x").parent)
    sample = sample_responses(rows, rc["split"], rc["n_responses"], rc["keep_quality"], cfg["seed"])
    write_jsonl(rel(cfg, "ragtruth_sample.jsonl"), sample)
    sents = []
    for r in sample:
        for j, s in enumerate(split_sentences(r["response"])):
            sents.append({"sentence_id": f"{r['item_id']}#s{j}", "item_id": r["item_id"],
                          "prompt_id": r["prompt_id"], **s,
                          "unsupported": sentence_unsupported(s, r["halluc_spans"])})
    write_jsonl(rel(cfg, "ragtruth_sentences.jsonl"), sents)
    print(f"{len(sample)} responses (grounded rate {np.mean([r['gold'] for r in sample]):.3f}), "
          f"{len(sents)} sentences")
else:
    judges = [j["name"] for j in cfg["judges"]]
    frozen = json.load(open(rel(cfg, "panel.json")))
    resp = P.responses(cfg, "ragtruth")
    ids = [r["item_id"] for r in resp]
    canon, _ = P.load_judgments(cfg, "ragtruth", "response", judges, ids, need_draws=False)
    gold = np.array([r["gold"] for r in resp])
    res = compare_panels(canon, gold, [r["prompt_id"] for r in resp],
                         small=frozen["member_idx"], large=list(range(len(judges))),
                         n_boot=cfg["panel"]["n_boot"], seed=cfg["seed"])
    res["small_panel"], res["large_panel"] = frozen["members"], judges

    pw = np.load(rel(cfg, "probe", "probe_weights.npz"))
    pj = json.load(open(rel(cfg, "probe", "probe.json")))
    z = np.load(art(cfg, "features", "ragtruth.npz"))
    li = z["layers"].tolist().index(int(pw["layer"]))
    lab = {s["sentence_id"]: s["unsupported"] for s in P.sentences(cfg, "ragtruth")}
    X = z["features"][:, li].astype(np.float32)
    y = np.array([lab[s] for s in z["sentence_ids"].tolist()])
    scores = [((X - pw["mean"][k]) / pw["std"][k]) @ pw["w"][k] + pw["b"][k] for k in range(len(pw["b"]))]
    per_seed = [auroc(s, y) for s in scores]
    res_probe = {
        "n_sentences": int(len(y)), "unsupported_rate": float(y.mean()),
        "probe_auroc_per_seed": per_seed, "probe_auroc_mean": float(np.mean(per_seed)),
        "probe_auroc_sd": float(np.std(per_seed, ddof=1)),
        "mean_logprob_auroc": auroc(-z["mean_logprob"], y),
        "gating_frozen_threshold": apply_gate(np.mean(scores, 0), y, pj["threshold_seed_mean_logit"]),
    }
    write_json(results_path(cfg, "ragtruth_transfer.json"), {"panel": res, "probe": res_probe})
    print(f"RAGTruth: {len(frozen['members'])}-judge {res['small_agreement_pct']:.1f}% vs "
          f"{len(judges)}-judge {res['large_agreement_pct']:.1f}%; probe AUROC {res_probe['probe_auroc_mean']:.3f}")
