# Released data (written by the scripts; empty until the pipeline is run)

| file | rows | fields |
|---|---|---|
| `facts_prompts.jsonl` | sampled FACTS prompts | `prompt_id` (= `facts-<row index in examples.csv>`), FACTS columns |
| `responses.jsonl` | prompt × generator | `item_id`, `prompt_id`, `generator`, `user_request`, `context_document`, `full_prompt`, `response` |
| `splits.json` | — | `prompt_split`: prompt_id → `dev`/`test` |
| `labels/responses.jsonl` | responses | `ann_a`, `ann_b` (1 = grounded), `gold` (agreed or adjudicated), `ystar` = [P(not grounded), P(grounded)] |
| `sentences.jsonl` | sentences | `sentence_id`, `item_id`, `prompt_id`, `split`, `start`, `end` (char offsets in `response`), `text` |
| `labels/sentences_dev_panel.jsonl` | dev sentences | `unsupported` from the frozen panel |
| `labels/sentences_test_human.jsonl` | sampled test sentences | `unsupported` (human; adjudicated), `ann_a`, `ann_b` |
| `panel.json` | — | frozen panel selected on dev |
| `probe/` | — | probe weights per seed, layer, gating threshold |
| `ragtruth_sample.jsonl`, `ragtruth_sentences.jsonl` | RAGTruth sample | human spans, response `gold`, sentence `unsupported` |
