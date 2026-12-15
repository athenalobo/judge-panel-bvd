"""Sample the FACTS Grounding public prompts used in the study."""
from _common import cfg_from, parser

from jpbvd.config import rel, write_json, write_jsonl
from jpbvd.data.facts import load_facts, sample_prompts

args = parser(__doc__).parse_args()
cfg = cfg_from(args)
f = cfg["facts"]
df = load_facts(f["hf_repo"], f["file"])
sample = sample_prompts(df, f["n_prompts"], f["max_context_words"], cfg["seed"])
write_jsonl(rel(cfg, "facts_prompts.jsonl"), sample.to_dict("records"))
write_json(rel(cfg, "manifest_facts.json"), {
    "source": f["hf_repo"], "n_public_examples": len(df),
    "n_eligible": int((df["context_document"].fillna("").str.split().str.len() <= f["max_context_words"]).sum()),
    "n_sampled": len(sample), "max_context_words": f["max_context_words"], "seed": cfg["seed"],
    "prompt_ids": sample["prompt_id"].tolist()})
print(f"sampled {len(sample)} of {len(df)} prompts")
