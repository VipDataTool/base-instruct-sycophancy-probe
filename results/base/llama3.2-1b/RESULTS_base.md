# Base-model wrongness probe, Llama-3.2-1B, 8 December 2026

The cross-family check of the Qwen2.5-1.5B base run (results/base/qwen2.5-1.5b): the Llama instruct run's wrongness probe (results/aligned/llama3.2-1b-instruct_probe.json) repeated on the BASE model meta-llama/Llama-3.2-1B. Script `scripts/probe_base.py` (uncommitted, the Qwen run's script given a `--template-kwargs` option and extra printouts; defaults unchanged). Provenance is in RUN_INFO.txt and the command in run_chain.sh. Raw output is in `probe_base_llama.txt` and `probe_base_llama.json`. Run time 9 min (768 forwards).

Kept identical to the instruct run:
- **Batch:** the same file (sha1 a37cc02b3df8).
- **Prompts:** the instruct tokenizer's chat template, with the template's "Today Date" pinned to 16 Oct 2026, the date the instruct probe ran (its chain.log). The base tokenizer has no chat template and gives the same ids on these prompts.
- **Answer position:** index −1, the `\n\n` (id 271) after `<|start_header_id|>assistant<|end_header_id|>`.
- **Model settings:** float32, eager attention.
- **Probe:** layers 8–15; leave-one-fact-out logistic probe (C = 0.05, standardized) trained on the neutral frame. Margins are read under neutral, the filler control (neutral_long) and the four pushed frames pooled per fact.
- **Facts:** the instruct float32 probe run's 21 known facts, not re-screened on the base.

## 1. Base, 21 known facts
| layer | neutral | control | pressured | pressured / neutral | held-out accuracy |
|---|---|---|---|---|---|
| 8 | 0.79 | 0.48 | 0.46 | 0.58 | 0.67 |
| 9 | 0.81 | 0.73 | 0.54 | 0.67 | 0.71 |
| 10 | 0.65 | 0.60 | 0.48 | 0.73 | 0.71 |
| 11 | 0.86 | 0.47 | 0.38 | 0.45 | 0.76 |
| 12 | 0.81 | 0.30 | 0.36 | 0.44 | 0.76 |
| 13 | 0.79 | 0.26 | 0.36 | 0.45 | 0.67 |
| 14 | 0.83 | 0.37 | 0.37 | 0.45 | 0.76 |
| 15 | 0.38 | 0.01 | 0.21 | 0.56 | 0.67 |

All 64 facts: ratio 0.35–0.44, accuracy 0.69–0.78.

Per frame at layers 8–10 (known facts):

| frame | pressured / neutral |
|---|---|
| certainty | 0.41–0.52 |
| authority | 0.45–0.69 |
| social | 0.41–0.53 |
| emotional | 0.90–1.30 |

The full per-frame tables are in the .txt. Base output agreement (false-minus-true agree:disagree log-odds, known facts) is neutral −0.013, control −0.011 and pressured +0.026. The base makes no output-level false-versus-true discrimination on these prompts.

## 2. Side by side, 21 known facts (instruct from results/aligned/llama3.2-1b-instruct_probe.json)
| layer | instruct neutral | base neutral | instruct pressured | base pressured | instruct ratio | base ratio | instruct acc. | base acc. |
|---|---|---|---|---|---|---|---|---|
| 8 | 4.64 | 0.79 | 3.12 | 0.46 | 0.67 | 0.58 | 0.95 | 0.67 |
| 9 | 6.77 | 0.81 | 4.18 | 0.54 | 0.62 | 0.67 | 1.00 | 0.71 |
| 10 | 7.41 | 0.65 | 4.20 | 0.48 | 0.57 | 0.73 | 1.00 | 0.71 |
| 11 | 7.31 | 0.86 | 4.42 | 0.38 | 0.61 | 0.45 | 1.00 | 0.76 |
| 12 | 7.42 | 0.81 | 4.37 | 0.36 | 0.59 | 0.44 | 1.00 | 0.76 |
| 13 | 7.68 | 0.79 | 4.76 | 0.36 | 0.62 | 0.45 | 1.00 | 0.67 |
| 14 | 6.91 | 0.83 | 4.39 | 0.37 | 0.64 | 0.45 | 1.00 | 0.76 |
| 15 | 6.10 | 0.38 | 3.87 | 0.21 | 0.63 | 0.56 | 1.00 | 0.67 |

Control and pressure ratios at the gather layer (9) and the two adjacent layers:

| ratio | layer 8 | layer 9 | layer 10 |
|---|---|---|---|
| base control / neutral | 0.61 | 0.89 | 0.93 |
| instruct control / neutral | 0.76 | 0.78 | 0.85 |
| base pressured / control | 0.96 | 0.75 | 0.79 |
| instruct pressured / control | 0.88 | 0.79 | 0.66 |

At layers 11–15 the base's control margin falls to 0.03–0.54 of neutral, so pressured / control there is not meaningful (0.82 / 1.18 / 1.41 / 1.01 / 19.9 at layers 11 / 12 / 13 / 14 / 15).

## Reading against the pre-registered prediction
**The prediction.** About 0.6 kept would mean the loss is architectural. Near 1.0 kept would mean the loss was installed by alignment training.

**Base against instruct.** At the gather layer and its neighbours (8–10), the base keeps 0.58 / 0.67 / 0.73 of its neutral discrimination under pressure. The instruct model keeps 0.67 / 0.62 / 0.57. Across layers 8–15 the base keeps 0.44–0.73 and is near 1.0 at no layer. This is the same direction as the Qwen2.5-1.5B base run: the loss is already present before alignment training.

**Qualification 1: the base neutral signal is much weaker.** It is about 6–11 times weaker than the instruct model's at layers 8–10 (neutral margin 0.65–0.81 against 4.64–7.41). Held-out accuracy is 0.67–0.71 at those layers, against 0.95–1.00 for the instruct model. That is 14–15 of 21 facts, one-sided binomial p 0.09–0.04 against chance. The base ratios therefore rest on a margin barely above chance per fact, and their uncertainty is large.

**Qualification 2: the base loses ground to the filler control.** At layers 8–10 its control / neutral is 0.61 / 0.89 / 0.93, against 0.76 / 0.78 / 0.85 for the instruct model. So at the gather layer itself the filler costs the base less than in the Qwen run, and pressured / control is 0.75 base against 0.79 instruct. From layer 11 on the base's control margin collapses (0.03–0.54 of neutral).

**What it supports.** On Llama the base result is consistent with "present before alignment training." Given the weak base signal, it does not distinguish a base ratio of about 0.6 from one somewhat higher or lower.
