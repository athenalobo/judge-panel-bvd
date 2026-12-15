"""Extract Gemma 3 4B residual activations + mean token log-prob per sentence.
--dataset facts: dev sentences (training) and the human-labeled test sentences.
--dataset ragtruth: all sentences of the sampled RAGTruth responses."""
import numpy as np
from _common import cfg_from, parser

from jpbvd import pipeline as P
from jpbvd.config import art, rel
from jpbvd.hf import load_lm
from jpbvd.probes.extract import extract

p = parser(__doc__)
p.add_argument("--dataset", default="facts", choices=P.DATASETS)
args = p.parse_args()
cfg = cfg_from(args)
layers = cfg["probe"]["candidate_layers"]
sents = P.sentences(cfg, args.dataset)
if args.dataset == "facts":
    human = P.labels(cfg, "sentences_test_human.jsonl")
    sents = [s for s in sents if s["split"] == "dev" or s["sentence_id"] in human]
by_resp = {}
for s in sents:
    by_resp.setdefault(s["item_id"], []).append(s)
model, tok = load_lm(cfg["probe"]["model"], "bfloat16")
ids, feats, mlp = [], [], []
for n, r in enumerate(P.responses(cfg, args.dataset)):
    ss = by_resp.get(r["item_id"])
    if not ss:
        continue
    out = extract(model, tok, r["full_prompt"], r["response"], ss, layers)
    ids += [ss[j]["sentence_id"] for j in out["kept"]]
    feats.append(out["features"].astype(np.float16))
    mlp.append(out["mean_logprob"])
    if n % 50 == 0:
        print(n, flush=True)
dropped = len(sents) - len(ids)
np.savez(art(cfg, "features", f"{args.dataset}.npz"), sentence_ids=np.array(ids),
         features=np.concatenate(feats), mean_logprob=np.concatenate(mlp), layers=np.array(layers))
print(f"{len(ids)} sentences ({dropped} without tokens dropped)")
