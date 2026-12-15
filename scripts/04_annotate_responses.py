"""Response-level human labels.  `export` writes blank sheets; `merge` computes
Cohen's kappa, writes an adjudication sheet for disagreements, and once that is
filled writes data/release/labels/responses.jsonl."""
from _common import cfg_from, parser

from jpbvd.annotation import export_sheet, merge_two
from jpbvd.config import read_jsonl, rel, write_json, write_jsonl

p = parser(__doc__)
p.add_argument("action", choices=["export", "merge"])
args = p.parse_args()
cfg = cfg_from(args)
d = rel(cfg, "annotation", "responses", "x").parent
if args.action == "export":
    resp = read_jsonl(rel(cfg, "responses.jsonl"))
    import numpy as np
    order = np.random.default_rng(cfg["seed"]).permutation(len(resp))  # hide generator ordering
    rows = [resp[i] for i in order]
    cols = ["item_id", "user_request", "context_document", "response"]
    for who in ("annotator_a", "annotator_b"):
        export_sheet(rows, cols, d / f"{who}.csv")
    print(f"wrote blank sheets to {d}; label: 1 = grounded, 0 = not grounded")
else:
    res = merge_two(d / "annotator_a.csv", d / "annotator_b.csv", d / "adjudication.csv",
                    adjudication_out=d / "adjudication.csv")
    summary = {k: v for k, v in res.items() if k != "labels"}
    write_json(rel(cfg, "labels", "responses_agreement.json"), summary)
    print(summary)
    if res["n_unadjudicated"]:
        print(f"fill {d / 'adjudication.csv'} and rerun merge")
    else:
        write_jsonl(rel(cfg, "labels", "responses.jsonl"), res["labels"])
