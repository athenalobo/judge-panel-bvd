#!/usr/bin/env bash
# End-to-end reproduction.  Steps marked HUMAN stop until annotation sheets are filled.
# Model steps need a GPU and access to the gated Gemma / Llama checkpoints on Hugging Face.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
JUDGES=$($PY -c "import yaml;print(' '.join(j['name'] for j in yaml.safe_load(open('../configs/default.yaml'))['judges']))")
NGEN=$($PY -c "import yaml;print(len(yaml.safe_load(open('../configs/default.yaml'))['generators']))")
stage=${1:-all}

if [[ $stage == all || $stage == data ]]; then
  $PY 01_prepare_facts.py
  for g in $(seq 0 $((NGEN-1))); do $PY 02_generate.py --generator "$g"; done
  $PY 02_generate.py --merge
  $PY 03_split.py
  $PY 04_annotate_responses.py export
  $PY 07_sentences.py segment
  $PY 07_sentences.py export
  $PY 11_ragtruth.py prepare
  echo "HUMAN: fill data/release/annotation/*/annotator_{a,b}.csv, then run: $0 labels"; exit 0
fi
if [[ $stage == labels ]]; then
  $PY 04_annotate_responses.py merge
  $PY 07_sentences.py merge
  echo "If adjudication sheets were written, fill them and rerun '$0 labels'; else run '$0 judges'"; exit 0
fi
if [[ $stage == judges ]]; then
  for j in $JUDGES; do
    $PY 05_judge.py --judge "$j" --dataset facts --level response
    $PY 05_judge.py --judge "$j" --dataset ragtruth --level response --canonical-only
  done
  $PY 06_panel.py
  for j in $($PY -c "import json;print(' '.join(json.load(open('../data/release/panel.json'))['members']))"); do
    $PY 05_judge.py --judge "$j" --dataset facts --level sentence --split dev --canonical-only
  done
  $PY 08_panel_label_sentences.py
  $PY 09_extract.py --dataset facts
  $PY 09_extract.py --dataset ragtruth
  $PY 10_probe.py
  $PY 11_ragtruth.py evaluate
fi
