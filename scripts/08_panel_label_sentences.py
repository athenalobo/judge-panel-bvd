"""Label DEV sentences with the frozen panel (canonical prompts; run 05_judge.py
--level sentence --split dev --canonical-only for each panel judge first)."""
import json

import numpy as np
from _common import cfg_from, parser

from jpbvd import pipeline as P
from jpbvd.config import rel, write_jsonl
from jpbvd.panel import panel_decision

args = parser(__doc__).parse_args()
cfg = cfg_from(args)
panel = json.load(open(rel(cfg, "panel.json")))["members"]
sents = [s for s in P.sentences(cfg) if s["split"] == "dev"]
ids = [s["sentence_id"] for s in sents]
canon, _ = P.load_judgments(cfg, "facts", "sentence", panel, ids, need_draws=False)
supported = panel_decision(canon, range(len(panel)))   # class 1 = "Yes, supported"
write_jsonl(rel(cfg, "labels", "sentences_dev_panel.jsonl"),
            [{"item_id": i, "prompt_id": s["prompt_id"], "unsupported": int(1 - y)}
             for i, s, y in zip(ids, sents, supported)])
print(f"{len(ids)} dev sentences, panel-unsupported rate {1 - supported.mean():.3f}")
