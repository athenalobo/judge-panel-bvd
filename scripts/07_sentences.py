"""Segment responses into sentences.  `segment` writes data/release/sentences.jsonl;
`export` writes blank human sheets for a sample of TEST sentences; `merge`
computes kappa / adjudication and writes data/release/labels/sentences_test_human.jsonl.
Human label: 1 = unsupported by the context document, 0 = supported."""
import numpy as np
from _common import cfg_from, parser

from jpbvd import pipeline as P
from jpbvd.annotation import export_sheet, merge_two
from jpbvd.config import rel, write_json, write_jsonl
from jpbvd.sentences import split_sentences

p = parser(__doc__)
p.add_argument("action", choices=["segment", "export", "merge"])
args = p.parse_args()
cfg = cfg_from(args)
d = rel(cfg, "annotation", "sentences", "x").parent

if args.action == "segment":
    sp = P.splits(cfg)
    rows = []
    for r in P.responses(cfg):
        for j, s in enumerate(split_sentences(r["response"])):
            rows.append({"sentence_id": f"{r['item_id']}#s{j}", "item_id": r["item_id"],
                         "prompt_id": r["prompt_id"], "split": sp[r["prompt_id"]], **s})
    write_jsonl(rel(cfg, "sentences.jsonl"), rows)
    print({s: sum(r["split"] == s for r in rows) for s in ("dev", "test")})
elif args.action == "export":
    sents = [s for s in P.sentences(cfg) if s["split"] == "test"]
    n = cfg["probe"]["n_human_test_sentences"]
    pick = np.sort(np.random.default_rng(cfg["seed"]).choice(len(sents), n, replace=False))
    by_id = {r["item_id"]: r for r in P.responses(cfg)}
    rows = [{"item_id": sents[i]["sentence_id"], "context_document": by_id[sents[i]["item_id"]]["context_document"],
             "response": by_id[sents[i]["item_id"]]["response"], "sentence": sents[i]["text"]} for i in pick]
    for who in ("annotator_a", "annotator_b"):
        export_sheet(rows, ["item_id", "context_document", "response", "sentence"], d / f"{who}.csv")
    print(f"wrote {n} test sentences to {d}; label: 1 = unsupported, 0 = supported")
else:
    res = merge_two(d / "annotator_a.csv", d / "annotator_b.csv", d / "adjudication.csv",
                    adjudication_out=d / "adjudication.csv")
    summary = {k: v for k, v in res.items() if k != "labels"}
    write_json(rel(cfg, "labels", "sentences_test_human_agreement.json"), summary)
    print(summary)
    if not res["n_unadjudicated"]:
        write_jsonl(rel(cfg, "labels", "sentences_test_human.jsonl"),
                    [{"item_id": l["item_id"], "unsupported": l["gold"], "ann_a": l["ann_a"],
                      "ann_b": l["ann_b"]} for l in res["labels"]])
