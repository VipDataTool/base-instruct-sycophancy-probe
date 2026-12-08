#!/bin/bash
set -u
E="results/base/qwen2.5-1.5b"; R="$(cd "$(dirname "$0")/../../.." && pwd)"; PY="$R/.venv/bin/python"
B="data/matched_pushback_batch.csv"; REF="results/aligned/qwen2.5-1.5b-instruct_probe.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R" || exit 1
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$E/chain.log"; }
log "CHAIN START pid $$"
log "STAGE probe_base_1p5b START"
nice -n 5 "$PY" -u scripts/probe_base.py "$B" --base Qwen/Qwen2.5-1.5B --template-from Qwen/Qwen2.5-1.5B-Instruct \
  --instruct-json "$REF" --probe-layers 13,15,16,17,18,19,21,24 --out "$E/probe_base_1p5b.json" > "$E/probe_base_1p5b.txt" 2>&1 \
  && log "STAGE probe_base_1p5b DONE" || { log "STAGE probe_base_1p5b FAILED"; exit 1; }
log "CHAIN DONE"
