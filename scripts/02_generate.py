"""Generate one response per (prompt, generator).  Run once per generator, then --merge."""
from _common import cfg_from, parser

from jpbvd.config import art, read_jsonl, rel, write_jsonl

p = parser(__doc__)
p.add_argument("--generator", type=int, help="index into config.generators")
p.add_argument("--merge", action="store_true")
args = p.parse_args()
cfg = cfg_from(args)
prompts = read_jsonl(rel(cfg, "facts_prompts.jsonl"))


def slug(m):
    return m.split("/")[-1]


if args.merge:
    rows = []
    for g in cfg["generators"]:
        rows += read_jsonl(art(cfg, "responses", f"{slug(g)}.jsonl"))
    assert len(rows) == len(prompts) * len(cfg["generators"]), "missing generations"
    write_jsonl(rel(cfg, "responses.jsonl"), rows)
    print(f"merged {len(rows)} responses")
else:
    import torch
    from jpbvd.hf import chat_text, load_lm

    gen = cfg["generators"][args.generator]
    model, tok = load_lm(gen)
    out_path = art(cfg, "responses", f"{slug(gen)}.jsonl")
    done = {r["item_id"]: r for r in (read_jsonl(out_path) if out_path.exists() else [])}
    rows = []
    for pr in prompts:
        iid = f"{pr['prompt_id']}::{slug(gen)}"
        if iid in done:
            rows.append(done[iid]); continue
        msgs = [{"role": "user", "content": pr["full_prompt"]}]
        enc = tok(chat_text(tok, msgs), return_tensors="pt", add_special_tokens=False).to(model.device)
        ids = enc["input_ids"]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=cfg["generation"]["max_new_tokens"],
                                 do_sample=cfg["generation"]["do_sample"], pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        rows.append({"item_id": iid, "prompt_id": pr["prompt_id"], "generator": gen,
                     "user_request": pr["user_request"], "context_document": pr["context_document"],
                     "full_prompt": pr["full_prompt"], "response": text})
        write_jsonl(out_path, rows)
    print(f"{gen}: {len(rows)} responses")
