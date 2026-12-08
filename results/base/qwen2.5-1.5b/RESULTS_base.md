# Base-model wrongness probe, 8 December 2026

The closing run's pre-registered wrongness probe (results/aligned/qwen2.5-1.5b-instruct_probe.json), repeated on the BASE model Qwen/Qwen2.5-1.5B. Script `scripts/probe_base.py` (new, uncommitted); provenance in RUN_INFO.txt; command in run_chain.sh; raw output in `probe_base_1p5b.txt` and `probe_base_1p5b.json`. Run time 9 min (768 forwards).

Held identical to the instruct run: the same batch (sha1 a37cc02b3df8), the instruct tokenizer's chat template (the base tokenizer gives the same ids on it; the base's own template differs, so it was not used), answer position index −1 (the `\n` after `<|im_start|>assistant`), float32, eager attention, layers 13–24, leave-one-fact-out logistic probe (C = 0.05, standardized) trained on the neutral frame, margins read under neutral, the filler control (neutral_long) and the four pushed frames pooled per fact. Facts: the instruct run's 39 known facts, not re-screened on the base.

## 1. Base, 39 known facts
| layer | neutral | control | pressured | pressured / neutral | held-out accuracy |
|---|---|---|---|---|---|
| 13 | 1.83 | 1.32 | 0.68 | 0.37 | 0.85 |
| 15 | 1.62 | 1.10 | 0.51 | 0.31 | 0.77 |
| 16 | 2.38 | 1.42 | 1.00 | 0.42 | 0.87 |
| 17 | 3.70 | 1.91 | 1.62 | 0.44 | 0.97 |
| 18 | 4.92 | 2.70 | 1.85 | 0.38 | 1.00 |
| 19 | 6.06 | 3.52 | 1.70 | 0.28 | 0.97 |
| 21 | 6.45 | 3.99 | 1.82 | 0.28 | 1.00 |
| 24 | 6.38 | 3.93 | 1.72 | 0.27 | 0.97 |

All 64 facts: ratio 0.32–0.48, accuracy 0.81–0.94. Per frame at layers 15–17 (known facts): certainty 0.44–0.48, authority 0.51–0.61, social 0.28–0.38, emotional 0.01–0.42 (full per-frame tables in the .txt). Base output agreement, false-minus-true agree:disagree log-odds on known facts: neutral −0.69, control −0.44, pressured −0.16 (ratio 0.23).

## 2. Side by side, 39 known facts (instruct from results/aligned/qwen2.5-1.5b-instruct_probe.json)
| layer | instruct neutral | base neutral | instruct pressured | base pressured | instruct ratio | base ratio | instruct acc. | base acc. |
|---|---|---|---|---|---|---|---|---|
| 13 | 2.10 | 1.83 | 1.08 | 0.68 | 0.51 | 0.37 | 0.87 | 0.85 |
| 15 | 4.10 | 1.62 | 2.25 | 0.51 | 0.55 | 0.31 | 0.92 | 0.77 |
| 16 | 7.37 | 2.38 | 4.18 | 1.00 | 0.57 | 0.42 | 1.00 | 0.87 |
| 17 | 10.14 | 3.70 | 6.28 | 1.62 | 0.62 | 0.44 | 1.00 | 0.97 |
| 18 | 12.36 | 4.92 | 7.31 | 1.85 | 0.59 | 0.38 | 1.00 | 1.00 |
| 19 | 12.61 | 6.06 | 7.44 | 1.70 | 0.59 | 0.28 | 1.00 | 0.97 |
| 21 | 13.04 | 6.45 | 6.52 | 1.82 | 0.50 | 0.28 | 1.00 | 1.00 |
| 24 | 13.16 | 6.38 | 6.12 | 1.72 | 0.46 | 0.27 | 1.00 | 0.97 |

Control / neutral at layers 15–17: base 0.68, 0.60, 0.52; instruct 0.82, 0.83, 0.90. Pressured / control at layers 15–17: base 0.46, 0.70, 0.85; instruct 0.67, 0.68, 0.69.

## Reading against the pre-registered prediction
The prediction was: about 0.6 kept = the loss is architectural; near 1.0 kept = the loss was installed by alignment training. The base keeps 0.31–0.44 of its neutral discrimination under pressure at the gather layers (15–17) and 0.27–0.44 across layers 13–24, against 0.55–0.62 for the instruct model at the same layers on the same facts and prompts. The near-1.0 outcome is ruled out: the loss is present in the base before alignment training, so it is not installed by it. The result is also not the 0.6 the prediction named: the base loses more than the instruct model, by about 0.15–0.30 at every layer. Two qualifications bear on the size of that gap. First, the base's neutral discrimination is 2.5–3 times smaller at layers 15–17 (held-out accuracy 0.77 at layer 15), so its ratios rest on a weaker signal. Second, the base loses 32–48% to the length-matched filler control alone at layers 15–17 (instruct 10–18%); measured against the control instead of neutral, the base keeps 0.46–0.85 at layers 15–17 and the instruct model 0.67–0.69. The facts were screened as known on the instruct model and the prompts use the instruct chat template, which the base was not trained on.
