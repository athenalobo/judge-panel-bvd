# judge-panel-bvd

Bias–variance–diversity analysis of LLM-as-judge panels under cross-entropy loss,
plus residual-stream probes for flagging unsupported sentences.

> **Status:** the code is complete and tested, but **no experimental results are in this
> repository yet.** The numbers only exist once you run the pipeline: that takes GPU
> time for the judge and probe models and two human annotators for the labels.
> Every reported number is written to `results/*.json` by the scripts below. Don't
> quote a number unless it is in one of those files.

## What it does

1. **Decomposition.** Extends the unified ensemble-diversity theory of Wood et al.
   (*A Unified Theory of Diversity in Ensemble Learning*, JMLR 24, 2023) to a panel of
   LLM judges. Each open judge is an ensemble member. The stochastic "training"
   variable *D* is one draw of (rubric paraphrase, few-shot demonstration set). Under
   cross-entropy the combiner is the normalized geometric mean, and the expected
   risk splits exactly into

   ```
   E_y E_D[-log q̄_y] = noise + avg bias + avg variance − diversity
     noise     = H(y*)                          y* = mean of the two annotators' labels
     bias      = Σ_i w_i KL(y* ‖ q°_i)          q°_i ∝ exp(E_D log q_i)
     variance  = Σ_i w_i E_D KL(q°_i ‖ q_i)
     diversity = E_D Σ_i w_i KL(q̄ ‖ q_i)       q̄ ∝ exp(Σ_i w_i log q_i)
   ```

   (`src/jpbvd/decomposition.py`). The identity holds exactly for empirical
   expectations; the tests check it against brute-force computation.
2. **Data.** Samples 300 prompts from the FACTS Grounding public set (860 examples,
   CC-BY-4.0). Four open generators write one response each, giving 1,200 responses.
   Two annotators label each response independently. The scripts compute Cohen's κ
   and send disagreements to an adjudication sheet. The split is prompt-disjoint:
   150/150 prompts, so 600/600 responses for dev/test.
3. **Panel selection (dev only).** Every k-judge subset is decomposed on dev, and the
   panel with the lowest decomposed expected loss (bias + variance − diversity) is
   frozen to `data/release/panel.json`. On test, that panel is compared with the
   all-judge panel. Agreement is measured against the adjudicated human label, using
   one canonical-prompt call per judge. The CI of the gap comes from a
   prompt-clustered bootstrap (resample prompts, keep all their responses). The
   judge-call reduction is reported too (3 of 5 judges means 40% fewer calls). The
   scripts also report pairwise diversity for same-family vs. cross-family judge pairs.
4. **Probes.** Activations come from Gemma 3 4B: the residual stream
   (`hidden_states[l]`) at each sentence's last token. Logistic-regression probes are
   trained in **JAX / Flax NNX** on panel-labeled dev sentences. The layer is chosen
   on dev only, from prompt-grouped validation AUROC averaged over seeds. Evaluation
   uses human-labeled sentences from test prompts: AUROC (mean and SD over 5 seeds)
   against a mean token log-prob baseline. Gating thresholds the probe score at the
   dev quantile that keeps 90% of sentences. The scripts report the unsupported rate
   before and after gating, and the actual retention.
5. **Out-of-domain transfer.** 1,000 RAGTruth test responses with human span labels
   (quality = good). Panel membership and probe threshold stay frozen. A response is
   grounded if it has no hallucinated span. A sentence is unsupported if it overlaps a
   hallucinated span.

## Default judges and generators (`configs/default.yaml`)

| role | models |
|---|---|
| judges (family) | Gemma 3 4B-it, Gemma 3 12B-it (gemma) · Llama 3.1 8B-Instruct (llama) · Qwen 2.5 7B-Instruct, Qwen 2.5 14B-Instruct (qwen) |
| generators | Gemma 3 12B-it, Llama 3.1 8B-Instruct, Qwen 2.5 7B-Instruct, Mistral 7B-Instruct v0.3 |
| probe model | Gemma 3 4B-it |

All of these are settings in the config, not claims about anything. Note that some
judges share a model with the generators, so self-preference is possible. Swap them
in the config if that matters for your use.

A judge's verdict is the probability it gives to `Yes` vs. `No` at the first answer
position. This is the log-sum-exp over each word's single-token spellings,
renormalized over the two classes (`src/jpbvd/judges/score.py`).

## Running it

```bash
uv venv -p 3.12 && uv pip install -e ".[probe,models,dev]"
pytest                                   # unit tests (no GPU, no downloads)
python scripts/smoke_synthetic.py /tmp/jpbvd-smoke   # all non-model scripts on fake data
```

Full reproduction. This needs a GPU and Hugging Face access to the gated Gemma and
Llama checkpoints:

```bash
bash scripts/reproduce.sh data      # sample prompts, generate, split, export annotation sheets
# HUMAN: two annotators fill data/release/annotation/{responses,sentences}/annotator_{a,b}.csv
bash scripts/reproduce.sh labels    # kappa + adjudication sheets; fill them, rerun until done
bash scripts/reproduce.sh judges    # judges, decomposition, panel, probes, RAGTruth
```

| script | output |
|---|---|
| `01_prepare_facts.py` | `data/release/facts_prompts.jsonl`, `manifest_facts.json` |
| `02_generate.py` | `data/release/responses.jsonl` |
| `03_split.py` | `data/release/splits.json` |
| `04_annotate_responses.py export / merge` | `data/release/labels/responses.jsonl` (+ κ in `responses_agreement.json`) |
| `05_judge.py` | `artifacts/judgments/<dataset>_<level>/<judge>.npz` (canonical + R draws) |
| `06_panel.py` | `data/release/panel.json`, `results/dev_decomposition.json`, `results/test_panel.json` |
| `07_sentences.py segment / export / merge` | `data/release/sentences.jsonl`, `labels/sentences_test_human.jsonl` |
| `08_panel_label_sentences.py` | `data/release/labels/sentences_dev_panel.jsonl` |
| `09_extract.py` | `artifacts/features/<dataset>.npz` |
| `10_probe.py` | `data/release/probe/`, `results/test_probe.json` |
| `11_ragtruth.py prepare / evaluate` | `data/release/ragtruth_*.jsonl`, `results/ragtruth_transfer.json` |

Counts such as 9,600 dev sentences depend on what the generators write and what the
splitter produces. The scripts print and record the actual counts. The number of
human-verified test sentences (800) and RAGTruth responses (1,000) are fixed in the
config.

## Guarding against leakage

- Splits are by prompt, so all four responses to a prompt land in the same half.
- Panel choice, probe layer, probe early stopping and the gating threshold all use
  dev data only. Test and RAGTruth are read only after these are frozen.
- Few-shot demonstrations are hand-written (`data/fewshot/pool.jsonl`) and do not come
  from FACTS or RAGTruth.

## Verification done so far

- 29 unit tests: the decomposition identity (weighted and unweighted) and each term
  vs. brute force; κ, AUROC with ties, cluster bootstrap, split disjointness, sentence
  offsets, annotation merge and adjudication, panel selection, and Flax NNX probe
  training.
- Synthetic end-to-end run of every script that does not load a model.
- A real-model check with Qwen2.5-0.5B-Instruct:
  - `Yes`/`No` scoring matches the model's own next-token distribution.
  - Extracted features equal `hidden_states[l]` at the sentence's last token.
  - The mean log-prob matches a manual calculation.
  - Scripts 01→02→03→05 ran on real FACTS prompts.

## Data sources

FACTS Grounding public examples (`google/FACTS-grounding-public`, CC-BY-4.0).
RAGTruth (Niu et al., ACL 2024, `github.com/ParticleMedia/RAGTruth`). Check each
model's license before you release its generations.
