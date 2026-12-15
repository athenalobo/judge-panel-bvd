"""Synthetic end-to-end check of every script that does not load a model.

Fake judge log-probs and fake activations stand in for the GPU steps (02, 05,
09); everything else (split, decomposition, dev-only panel selection, test
evaluation, annotation merge/adjudication, panel sentence labels, probe
training, gating, RAGTruth prepare/evaluate) runs for real.  Nothing here is a
result.  Usage: python scripts/smoke_synthetic.py /tmp/jpbvd-smoke"""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml

REPO = Path(__file__).resolve().parents[1]
W = Path(sys.argv[1]); shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True)
sys.path.insert(0, str(REPO / "src"))
from jpbvd.config import write_jsonl, read_jsonl
from jpbvd.decomposition import log_normalize

cfg = yaml.safe_load(open(REPO / "configs/default.yaml"))
cfg.update(artifacts_dir=str(W / "art"), release_dir=str(W / "rel"), results_dir=str(W / "results"))
cfg["panel"]["n_boot"] = 300
cfg["probe"].update(n_human_test_sentences=60, candidate_layers=[2, 4], max_epochs=30, patience=5, lr=1e-2)
cfg["ragtruth"]["n_responses"] = 120
CF = W / "cfg.yaml"; yaml.safe_dump(cfg, open(CF, "w"))
rng = np.random.default_rng(0)
PY = sys.executable

def run2(script, *args):
    print("$", script, *args, flush=True)
    r = subprocess.run([PY, script, *args, "--config", str(CF)], cwd=REPO / "scripts", capture_output=True, text=True)
    print(r.stdout[-1500:])
    if r.returncode: print(r.stderr[-3000:]); sys.exit(1)

gens = cfg["generators"]
rows = []
for p in range(40):
    for g in gens:
        rows.append({"item_id": f"facts-{p:04d}::{g.split('/')[-1]}", "prompt_id": f"facts-{p:04d}", "generator": g,
                     "user_request": "Q?", "context_document": "Ctx.", "full_prompt": "P",
                     "response": "The sky is blue. Dr. Who said so in 1963. It rained 3.5 inches!\n- A bullet point here."})
write_jsonl(W / "rel/responses.jsonl", rows)
run2("03_split.py")
gold = rng.integers(0, 2, len(rows))
labs = []
for r, gld in zip(rows, gold):
    a = gld if rng.random() > 0.1 else 1 - gld
    labs.append({"item_id": r["item_id"], "ann_a": int(a), "ann_b": int(gld), "gold": int(gld), "ystar": [1 - (a + gld) / 2, (a + gld) / 2]})
write_jsonl(W / "rel/labels/responses.jsonl", labs)

def fake_judge(ids, truth, acc, R, path, noise=1.0, base=None):
    lg = np.where(np.asarray(truth) == 1, 1.0, -1.0) * acc + rng.normal(scale=noise, size=(R + 1, len(ids)))
    if base is not None: lg = base + 0.05 * rng.normal(size=lg.shape)
    lq = log_normalize(np.stack([-lg / 2, lg / 2], -1))
    d = {"item_ids": np.array(ids), "canon": lq[0]}
    if R: d["draws"] = lq[1:]
    Path(path).parent.mkdir(parents=True, exist_ok=True); np.savez(path, **d); return lg

ids = [r["item_id"] for r in rows]
J = [j["name"] for j in cfg["judges"]]
b = fake_judge(ids, gold, 1.5, 8, W / f"art/judgments/facts_response/{J[0]}.npz")
fake_judge(ids, gold, 1.5, 8, W / f"art/judgments/facts_response/{J[1]}.npz", base=b)
for j, acc in zip(J[2:], [1.4, 1.3, 1.2]):
    fake_judge(ids, gold, acc, 8, W / f"art/judgments/facts_response/{j}.npz")
run2("06_panel.py")
run2("07_sentences.py", "segment")
run2("07_sentences.py", "export")
d = W / "rel/annotation/sentences"
for who, flip in (("annotator_a", 0.0), ("annotator_b", 0.15)):
    df = pd.read_csv(d / f"{who}.csv"); t = (df["item_id"].str.contains("s1")).astype(int)
    df["label"] = np.where(rng.random(len(df)) < flip, 1 - t, t); df.to_csv(d / f"{who}.csv", index=False)
run2("07_sentences.py", "merge")
df = pd.read_csv(d / "adjudication.csv"); df["label"] = (df["item_id"].str.contains("s1")).astype(int); df.to_csv(d / "adjudication.csv", index=False)
run2("07_sentences.py", "merge")
panel = json.load(open(W / "rel/panel.json"))["members"]
sents = read_jsonl(W / "rel/sentences.jsonl")
dev_s = [s for s in sents if s["split"] == "dev"]
sup = np.array([0 if "#s1" in s["sentence_id"] else 1 for s in dev_s])
for j in panel:
    fake_judge([s["sentence_id"] for s in dev_s], sup, 2.0, 0, W / f"art/judgments/facts_sentence/{j}.npz")
run2("08_panel_label_sentences.py")
human = {r["item_id"] for r in read_jsonl(W / "rel/labels/sentences_test_human.jsonl")}
keep = [s for s in sents if s["split"] == "dev" or s["sentence_id"] in human]
def fake_feats(sids, path):
    y = np.array([1 if "#s1" in s else 0 for s in sids])
    X = rng.normal(size=(len(sids), 2, 16)); X[:, 1, 0] += 2 * y
    np.savez(path, sentence_ids=np.array(sids), features=X.astype(np.float16),
             mean_logprob=-1 - y + rng.normal(size=len(sids)), layers=np.array([2, 4]))
(W / "art/features").mkdir(parents=True, exist_ok=True); fake_feats([s["sentence_id"] for s in keep], W / "art/features/facts.npz")
run2("10_probe.py")
run2("11_ragtruth.py", "prepare")
rt = read_jsonl(W / "rel/ragtruth_sample.jsonl")
for j, acc in zip(J, [1.5, 1.5, 1.4, 1.3, 1.2]):
    fake_judge([r["item_id"] for r in rt], [r["gold"] for r in rt], acc, 0, W / f"art/judgments/ragtruth_response/{j}.npz")
rs = read_jsonl(W / "rel/ragtruth_sentences.jsonl")
y = np.array([s["unsupported"] for s in rs]); X = rng.normal(size=(len(rs), 2, 16)); X[:, 1, 0] += 2 * y
np.savez(W / "art/features/ragtruth.npz", sentence_ids=np.array([s["sentence_id"] for s in rs]), features=X.astype(np.float16),
         mean_logprob=rng.normal(size=len(rs)), layers=np.array([2, 4]))
run2("11_ragtruth.py", "evaluate")
print("SMOKE OK")
