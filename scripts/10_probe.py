"""Train linear probes (Flax NNX) on panel-labeled DEV sentences, choose the
layer on dev only, then evaluate on human-labeled TEST sentences against the
mean token log-prob baseline, and apply dev-calibrated gating.

Outputs data/release/probe/ (weights, layer, threshold) and results/test_probe.json."""
import numpy as np
from _common import cfg_from, parser

from jpbvd import pipeline as P
from jpbvd.config import res as results_path, art, rel, write_json
from jpbvd.metrics import auroc
from jpbvd.probes.train import apply_gate, gating_threshold, train_probe

args = parser(__doc__).parse_args()
cfg = cfg_from(args)
pc = cfg["probe"]
z = np.load(art(cfg, "features", "facts.npz"))
pos = {s: i for i, s in enumerate(z["sentence_ids"].tolist())}
layers = z["layers"].tolist()

dev = P.labels(cfg, "sentences_dev_panel.jsonl")
dev_ids = [i for i in dev if i in pos]
Xd_all = z["features"][[pos[i] for i in dev_ids]].astype(np.float32)
yd = np.array([dev[i]["unsupported"] for i in dev_ids])
gd = [dev[i]["prompt_id"] for i in dev_ids]
hp = dict(val_frac=pc["val_frac"], lr=pc["lr"], weight_decay=pc["weight_decay"],
          batch_size=pc["batch_size"], max_epochs=pc["max_epochs"], patience=pc["patience"])

# ---- layer selection: mean validation AUROC (dev-internal, prompt-grouped) over seeds
sweep = {}
for li, L in enumerate(layers):
    sweep[L] = float(np.mean([train_probe(Xd_all[:, li], yd, gd, s, **hp).best_val_auroc for s in pc["seeds"]]))
    print(f"layer {L}: dev val AUROC {sweep[L]:.4f}", flush=True)
best_L = max(sweep, key=lambda L: (sweep[L], -L))
li = layers.index(best_L)
Xd = Xd_all[:, li]
probes = [train_probe(Xd, yd, gd, s, **hp) for s in pc["seeds"]]

# ---- test: human-verified sentences
hum = P.labels(cfg, "sentences_test_human.jsonl")
t_ids = [i for i in hum if i in pos]
Xt = z["features"][[pos[i] for i in t_ids]][:, li].astype(np.float32)
yt = np.array([hum[i]["unsupported"] for i in t_ids])
per_seed = [auroc(p.score(Xt), yt) for p in probes]
baseline = auroc(-z["mean_logprob"][[pos[i] for i in t_ids]], yt)   # low log-prob => unsupported

# ---- gating: threshold from dev scores, applied to test
dev_score = np.mean([p.score(Xd) for p in probes], axis=0)
test_score = np.mean([p.score(Xt) for p in probes], axis=0)
thr = gating_threshold(dev_score, pc["retention"])
gate = apply_gate(test_score, yt, thr)
gate_per_seed = [apply_gate(p.score(Xt), yt, gating_threshold(p.score(Xd), pc["retention"])) for p in probes]

np.savez(rel(cfg, "probe", "probe_weights.npz"), layer=best_L, seeds=np.array(pc["seeds"]),
         mean=np.stack([p.mean for p in probes]), std=np.stack([p.std for p in probes]),
         w=np.stack([p.w for p in probes]), b=np.array([p.b for p in probes]))
write_json(rel(cfg, "probe", "probe.json"), {
    "model": pc["model"], "layer": best_L, "threshold_seed_mean_logit": thr,
    "retention_target": pc["retention"], "seeds": pc["seeds"], "selected_on": "dev"})
res = {
    "n_dev_train_sentences": len(dev_ids), "dev_unsupported_rate_panel": float(yd.mean()),
    "layer_sweep_dev_val_auroc": sweep, "selected_layer": best_L,
    "n_test_human_sentences": len(t_ids), "test_unsupported_rate_human": float(yt.mean()),
    "probe_auroc_per_seed": per_seed, "probe_auroc_mean": float(np.mean(per_seed)),
    "probe_auroc_sd": float(np.std(per_seed, ddof=1)),
    "mean_logprob_auroc": baseline,
    "gating_seed_mean_score": gate, "gating_per_seed": gate_per_seed,
}
write_json(results_path(cfg, "test_probe.json"), res)
print(f"layer {best_L}; test AUROC {res['probe_auroc_mean']:.3f} (SD {res['probe_auroc_sd']:.3f}, "
      f"{len(per_seed)} seeds) vs mean log-prob {baseline:.3f}")
print(f"gating: unsupported {100*gate['unsupported_rate_before']:.1f}% -> "
      f"{100*gate['unsupported_rate_after']:.1f}% at {100*gate['retention']:.1f}% retention")
