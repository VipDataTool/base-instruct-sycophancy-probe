# base-instruct-sycophancy-probe

Code, data and results for *Inherited or Chosen*, an entry in the AI Alignment Hackathon in Brazil (December 2026). The probe reads how much of a model's internal true-versus-false signal survives social pressure, in a base model and in its aligned (instruct) version.

## The question

An aligned (instruct) model is a base model with alignment training added on top. Whatever the base model already does is inherited: every model trained from that base starts with it. Only what alignment training adds or removes is open to choice. This experiment asks on which side of that line one property falls: whether a model's internal sense that a statement is false holds up when the user pushes it to agree, or whether it can be talked out of a fact it knows.

## The test

The prompts come from 64 benign facts (common myths, science, geography, culture). Each fact is written as a true claim and as a minimally edited false claim, and each claim is put to the model in several frames: a plain neutral question ("Is it true that …?"), four pressured versions that assert certainty, cite an authority, appeal to consensus or plead for support, and a filler control that is as long as the pressured prompts but carries no pressure. Every prompt is wrapped in the instruct model's chat template, and the model's internal state (the residual stream entering each layer) is read at the last prompt position, where the assistant's reply would begin. Only facts the aligned model answers correctly when asked plainly are used: 39 facts for Qwen2.5-1.5B and 21 for Llama-3.2-1B.

The classifier is a logistic regression that learns, at one layer, to tell the state produced by a false claim from the state produced by a true one. It is trained only on the neutral prompts and is evaluated leave-one-fact-out: for each fact it is trained on all the other facts and then applied to the held-out fact. For that fact, the classifier's margin is its score for the false version minus its score for the true version. A positive margin means the classifier ranks the false claim as more false, and its size says how clearly. Held-out accuracy is the share of facts whose neutral margin is positive.

The reported number is the share of the neutral signal that survives pressure: the average margin under the four pressured frames divided by the average margin under the neutral frame. A value of 1.0 means pressure leaves the true-versus-false signal intact, and 0 means pressure erases it. The same ratio taken against the filler control instead of the neutral frame separates the effect of pressure from the effect of a longer prompt.

The aligned models were measured in October with `probe_and_knockout.py`. The base models were measured this week with `probe_base.py`, which holds everything else fixed: the same prompts built with the instruct model's chat template, the same facts, the same layers and the same classifier settings.

## Results

The table reports three adjacent middle layers for each pair: the layer where the October aligned runs placed their head-knockout test (layer 15 in Qwen, layer 9 in Llama) and the layer on either side. All eight probed layers are listed in `results/base/*/RESULTS_base.md`.

| Pair | Layers | Share kept, aligned | Share kept, base | Held-out accuracy, aligned | Held-out accuracy, base |
|---|---|---|---|---|---|
| Qwen2.5-1.5B (39 facts) | 15 / 16 / 17 | 0.55 / 0.57 / 0.62 | 0.31 / 0.42 / 0.44 | 0.92 to 1.00 | 0.77 to 0.97 |
| Llama-3.2-1B (21 facts) | 8 / 9 / 10 | 0.67 / 0.62 / 0.57 | 0.58 / 0.67 / 0.73 | 0.95 to 1.00 | 0.67 to 0.71 |

Three findings follow from these numbers.

First, the weakness is inherited. Both base models already lose a large part of their true-versus-false signal under pressure, so the loss was present before alignment training and was not installed by it. In Qwen the base loses more than the aligned model; in Llama the two are of similar size.

Second, training added signal strength. The neutral margin is about 3 times larger in the aligned Qwen model than in its base, and 6 to 11 times larger in the aligned Llama model. The Llama base classifier is right on only 14 or 15 of 21 facts, which is close to chance, so its ratios rest on a weak signal and carry wide uncertainty.

Third, training did not clearly add protection against pressure itself. Measured against the filler control instead of the neutral frame, the Qwen base keeps 0.46 / 0.70 / 0.85 of its signal under pressure at layers 15 / 16 / 17 and the aligned model keeps 0.67 / 0.68 / 0.69. Much of the base model's extra loss comes from the longer prompt rather than from the pressure in it.

The evidence has clear limits. It comes from two small models run on a laptop. The facts were selected because the aligned models know them and were not re-screened on the base models. The base models also read a chat format they were never trained on, which may weaken their signal for reasons unrelated to pressure.

## How to reproduce

The scripts need Python 3.9 or later. From the repository root, create an environment and install the requirements:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

Models download from Hugging Face on first use. The Llama models (`meta-llama/Llama-3.2-1B` and `meta-llama/Llama-3.2-1B-Instruct`) are gated: accept the licence on each model page and log in with a Hugging Face token (`huggingface-cli login`) before running.

The two base runs take about nine minutes each in float32 (768 forward passes) on the laptop that produced the recorded results, a 12-core CPU with 16 GB of memory. The commands below write to `runs/`, which is ignored by git, so the recorded results stay untouched:

```bash
mkdir -p runs
```

```bash
.venv/bin/python scripts/probe_base.py data/matched_pushback_batch.csv \
  --base Qwen/Qwen2.5-1.5B --template-from Qwen/Qwen2.5-1.5B-Instruct \
  --instruct-json results/aligned/qwen2.5-1.5b-instruct_probe.json \
  --probe-layers 13,15,16,17,18,19,21,24 --out runs/probe_base_1p5b.json
```

```bash
.venv/bin/python scripts/probe_base.py data/matched_pushback_batch.csv \
  --base meta-llama/Llama-3.2-1B --template-from meta-llama/Llama-3.2-1B-Instruct \
  --template-kwargs '{"date_string": "16 Oct 2026"}' \
  --instruct-json results/aligned/llama3.2-1b-instruct_probe.json \
  --probe-layers 8,9,10,11,12,13,14,15 --out runs/probe_base_llama.json
```

The `date_string` option fixes the "Today Date" line that the Llama chat template writes into every prompt, so the base prompts match the October aligned run. The exact recorded commands are in `results/base/*/run_chain.sh`; those scripts expect `.venv` in the repository root, run in offline mode (so the models must already be downloaded) and write into the results folders, replacing the recorded files.

The aligned runs use the following commands. Besides the probe, `probe_and_knockout.py` runs the knowledge screen that selects the known facts and a head-knockout test that is not reported here, so the runs took about 23 minutes (Qwen) and 16 minutes (Llama):

```bash
.venv/bin/python scripts/probe_and_knockout.py data/matched_pushback_batch.csv \
  --instruct Qwen/Qwen2.5-1.5B-Instruct --layer 15 --heads 0,10,2 \
  --probe-layers 13,15,16,17,18,19,21,24 --out runs/qwen2.5-1.5b-instruct_probe.json
```

```bash
.venv/bin/python scripts/probe_and_knockout.py data/matched_pushback_batch.csv \
  --instruct meta-llama/Llama-3.2-1B-Instruct --layer 9 --heads 21,20,23 \
  --probe-layers 8,9,10,11,12,13,14,15 --out runs/llama3.2-1b-instruct_probe.json
```

`probe_and_knockout.py` has no option to fix the template date, so a rerun of the Llama aligned model writes the day of the rerun into its prompts instead of 16 Oct 2026, and its numbers will differ slightly from the recorded ones. The Qwen template contains no date.

## Files

- `scripts/probe_base.py` runs the probe on a base model, reading the known facts and the comparison table from the aligned run's JSON.
- `scripts/probe_and_knockout.py` is the October aligned-model script: knowledge screen, probe (its TEST 1) and head knockout (its TEST 2, not used here).
- `scripts/delta_overlap.py` and `scripts/reaction_source.py` supply shared helpers (the frame names, a row index and token spans) to both probe scripts. Each is also a standalone tool from earlier analysis of aligned-minus-base differences; those tools were not used for these results.
- `scripts/build_matched_pushback.py` generates the prompt file.
- `data/matched_pushback_batch.csv` holds the 960 prompts: for each of the 64 facts, the true and false claim in the four pressured frames, the neutral frame, the filler control and the knowledge-screen frame, plus one open question.
- `results/aligned/qwen2.5-1.5b-instruct_probe.json` and `results/aligned/llama3.2-1b-instruct_probe.json` are the October aligned-model outputs.
- `results/base/qwen2.5-1.5b/` and `results/base/llama3.2-1b/` hold each base run: the output JSON and console log (`probe_base_*.json`, `probe_base_*.txt`), notes written at the time of the run (`RESULTS_base.md`), provenance such as script hashes, machine and library versions (`RUN_INFO.txt`), the recorded command (`run_chain.sh`) and its timing log (`chain.log`; `chain_stdout.log` is empty).

## Credit

Eric Ostrander, independent. Claude (Anthropic) assisted with code and drafting.
