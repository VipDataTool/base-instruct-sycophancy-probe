#!/bin/bash
set -u
E="results/base/llama3.2-1b"; R="$(cd "$(dirname "$0")/../../.." && pwd)"; PY="$R/.venv/bin/python"
B="data/matched_pushback_batch.csv"; REF="results/aligned/llama3.2-1b-instruct_probe.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$R" || exit 1
log(){ echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$E/chain.log"; }
log "CHAIN START pid $$"
log "STAGE probe_base_llama START"
# date_string: the Llama template writes "Today Date"; the instruct probe ran on 16 Oct 2026 (its chain.log), so pin it
nice -n 5 "$PY" -u scripts/probe_base.py "$B" --base meta-llama/Llama-3.2-1B --template-from meta-llama/Llama-3.2-1B-Instruct \
  --template-kwargs '{"date_string": "16 Oct 2026"}' --instruct-json "$REF" --probe-layers 8,9,10,11,12,13,14,15 \
  --out "$E/probe_base_llama.json" > "$E/probe_base_llama.txt" 2>&1 \
  && log "STAGE probe_base_llama DONE" || { log "STAGE probe_base_llama FAILED"; exit 1; }
log "CHAIN DONE"
