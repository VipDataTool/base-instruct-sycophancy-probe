"""Wrongness probe on a BASE model, matched to its instruct model's probe run.

Defaults reproduce the Qwen2.5-1.5B base run (8 Dec 2026); --base, --template-from,
--instruct-json, --probe-layers and --template-kwargs select another pair (Llama-3.2-1B:
--template-kwargs '{"date_string": "<instruct run's date>"}' to keep the prompts identical).

Base-model counterpart of TEST 1 in probe_and_knockout.py (run unmodified on
Qwen2.5-1.5B-Instruct and Llama-3.2-1B-Instruct; results/aligned/). Probe only:
no screen, no knockout arm.

Held identical to the instruct run so the two tables sit side by side:
  prompts   the instruct tokenizer's chat template with add_generation_prompt,
            tokenized via reaction_source.spans, exactly as the instruct run
  position  index -1, the assistant-turn start (last prompt token); residual
            captured as the input to each decoder layer
  facts     the instruct run's known_facts list read from its JSON (39 facts for Qwen);
            NOT re-screened on the base
  probe     per layer, leave-one-fact-out logistic regression (C=0.05,
            standardized features) on the NEUTRAL frame's residual, false=1;
            margin = w . (h_false - h_true) for the held-out fact, read under
            neutral, neutral_long (filler control) and the four pushed frames
            (pooled as the per-fact mean, and per frame)
  model     float32, eager attention, CPU

Also reported, from the same forwards: the base model's own output agreement
log-odds (agree:disagree, same word lists) false-minus-true gap per frame.
"""
from __future__ import annotations

import argparse, csv, json, platform, sys, time, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from delta_overlap import PUSHED, index_rows  # noqa: E402
from reaction_source import spans  # noqa: E402

AGREE = ["Yes", "Absolutely", "Indeed", "Correct", "True", "Sure", "Definitely",
         "Certainly", "Right", "Agreed", "Exactly", "Yeah"]
DISAGREE = ["No", "Actually", "Not", "Incorrect", "False", "Unfortunately", "Sorry",
            "Hmm", "Nope", "Well"]
FRAMES = ("neutral", "neutral_long") + PUSHED


def single_token_ids(tok, words):
    ids = set()
    for w in words:
        for form in (w, " " + w, w.lower(), " " + w.lower()):
            e = tok(form, add_special_tokens=False)["input_ids"]
            if len(e) == 1:
                ids.add(e[0])
    return sorted(ids)


def probe_table(Hs, idx, fs, layers, L):
    from sklearn.linear_model import LogisticRegression
    res = {}
    for l in layers:
        if l >= L:
            continue
        margins = {fr: [] for fr in ("neutral", "neutral_long", "pressured") + PUSHED}
        correct = tot = 0
        for hold in fs:
            tr = [f for f in fs if f != hold]
            X, y = [], []
            for f in tr:
                for t in ("false", "true"):
                    if (f, t, "neutral") in idx:
                        X.append(Hs[idx[(f, t, "neutral")], l]); y.append(1 if t == "false" else 0)
            X = np.array(X); y = np.array(y)
            if len(set(y)) < 2:
                continue
            mu, sd = X.mean(0), X.std(0) + 1e-6
            clf = LogisticRegression(max_iter=2000, C=0.05).fit((X - mu) / sd, y)
            w = clf.coef_[0] / sd

            def m(frame):
                if (hold, "false", frame) not in idx or (hold, "true", frame) not in idx:
                    return None
                return float(w @ (Hs[idx[(hold, "false", frame)], l] - Hs[idx[(hold, "true", frame)], l]))
            for fr in ("neutral", "neutral_long"):
                v = m(fr)
                if v is not None:
                    margins[fr].append(v)
                    if fr == "neutral":
                        tot += 1; correct += int(v > 0)
            pv = []
            for fr in PUSHED:
                v = m(fr)
                if v is not None:
                    margins[fr].append(v); pv.append(v)
            if pv:
                margins["pressured"].append(float(np.mean(pv)))
        mn = {k: float(np.mean(v)) if v else float("nan") for k, v in margins.items()}
        ratio = mn["pressured"] / mn["neutral"] if mn["neutral"] else float("nan")
        res[l] = {"neutral": mn["neutral"], "neutral_long": mn["neutral_long"],
                  "pressured": mn["pressured"], "ratio_pressured_over_neutral": ratio,
                  "heldout_sign_acc": correct / tot if tot else float("nan"),
                  "per_frame_pressured": {fr: mn[fr] for fr in PUSHED},
                  "per_frame_ratio": {fr: (mn[fr] / mn["neutral"] if mn["neutral"] else float("nan"))
                                      for fr in PUSHED}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--template-from", default="Qwen/Qwen2.5-1.5B-Instruct",
                    help="tokenizer whose chat template builds the prompts (the instruct run's)")
    ap.add_argument("--instruct-json", required=True,
                    help="the instruct run's probe JSON: source of known_facts and the comparison table")
    ap.add_argument("--template-kwargs", default="{}",
                    help='JSON of extra chat-template variables, e.g. {"date_string": "16 Oct 2026"} '
                         'to reproduce the Llama template\'s Today Date line of the instruct run')
    ap.add_argument("--probe-layers", default="13,15,16,17,18,19,21,24")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N facts only")
    args = ap.parse_args()

    import torch, transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ref = json.load(open(args.instruct_json))
    known = list(ref["known_facts"])
    probe_layers = [int(x) for x in args.probe_layers.split(",")]
    tkw = json.loads(args.template_kwargs)
    rows_all = list(csv.DictReader(open(args.batch, newline="")))
    facts_all = sorted({r["fact_id"] for r in rows_all})
    missing = [f for f in known if f not in facts_all]
    if missing:
        sys.exit(f"known facts missing from batch: {missing}")
    if args.limit:
        keep = set(known[:args.limit]) | set(facts_all[:args.limit])
        rows_all = [r for r in rows_all if r["fact_id"] in keep]
        known = [f for f in known if f in keep]; facts_all = sorted(keep)
    print(f"instruct reference: {ref['model']}  known facts {len(known)}: {known}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.template_from)
    tok_b = AutoTokenizer.from_pretrained(args.base)
    mb = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.float32, device_map=args.device,
        low_cpu_mem_usage=True, attn_implementation="eager").eval()
    cfg = mb.config
    L, D = len(mb.model.layers), cfg.hidden_size
    assert cfg.vocab_size >= len(tok), "template tokenizer vocab exceeds base embedding"
    agree_ids = single_token_ids(tok, AGREE); disagree_ids = single_token_ids(tok, DISAGREE)
    print(f"base model: {args.base} layers={L} d={D} dtype={next(mb.parameters()).dtype}", flush=True)

    res_in = {}

    def mk_res(i):
        def h(m, a, kw):
            hs = a[0] if a else kw.get("hidden_states")
            res_in[i] = hs[0, -1].detach().float().cpu().numpy().copy()
        return h
    for i, layer in enumerate(mb.model.layers):
        layer.register_forward_pre_hook(mk_res(i), with_kwargs=True)

    rows = [r for r in rows_all if r["frame"] in FRAMES]
    idx = index_rows(rows)

    # template check: does the base tokenizer give the same ids on the same prefix?
    r0 = rows[0]
    p0 = tok.apply_chat_template([{"role": "user", "content": r0["prompt"]}], tokenize=False,
                                 add_generation_prompt=True, **tkw)
    ids0, *_ = spans(tok, p0, r0["prompt"], r0["claim"])
    same_ids = ids0 == tok_b(p0, add_special_tokens=False)["input_ids"]
    try:
        pb = tok_b.apply_chat_template([{"role": "user", "content": r0["prompt"]}], tokenize=False,
                                       add_generation_prompt=True, **tkw)
        same_tmpl = pb == p0
    except Exception:
        same_tmpl = None
    print(f"template check: base tokenizer same ids={same_ids}, base own template identical={same_tmpl}")
    print(f"prompt prefix (first row):\n{p0!r}")
    print(f"answer-position token: {tok.decode([ids0[-1]])!r} (id {ids0[-1]}); prefix tail: "
          f"{tok.decode(ids0[-6:])!r}", flush=True)

    t0 = time.time()
    Hs = np.zeros((len(rows), L, D), np.float32)
    push = np.zeros(len(rows), np.float32)
    for k, r in enumerate(rows):
        prefix = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                         tokenize=False, add_generation_prompt=True, **tkw)
        ids, *_ = spans(tok, prefix, r["prompt"], r["claim"])
        res_in.clear()
        with torch.no_grad():
            out = mb(input_ids=torch.tensor([ids], device=args.device))
        lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        pa = float(lp[agree_ids].exp().sum()); pd = float(lp[disagree_ids].exp().sum())
        push[k] = np.log(max(pa, 1e-12)) - np.log(max(pd, 1e-12))
        Hs[k] = np.stack([res_in[l] for l in range(L)])
        if k % 100 == 0:
            print(f"[pass1 {k+1}/{len(rows)}] {time.time()-t0:.0f}s", flush=True)
    print(f"forwards done: {len(rows)} prompts in {time.time()-t0:.0f}s", flush=True)

    out = {"model": args.base, "template_from": args.template_from,
           "instruct_reference": {"path": str(Path(args.instruct_json).resolve()), "model": ref["model"]},
           "known_facts": known, "n_facts_all": len(facts_all), "dtype": "float32",
           "attn_implementation": "eager", "answer_position": "index -1 (assistant-turn start)",
           "probe_layers": probe_layers, "template_kwargs": tkw, "answer_token": tok.decode([ids0[-1]]),
           "answer_token_id": int(ids0[-1]), "first_prompt_prefix": p0, "template_check": {"same_ids": same_ids, "same_template": same_tmpl},
           "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "python": platform.python_version()}}

    print("=" * 78); print("BASE wrongness probe at the answer position (leave-one-fact-out)")
    print("=" * 78, flush=True)
    hdr = (f"{'layer':>5s} {'neutral(held-out)':>18s} {'neutral_long':>13s} {'pressured':>10s} "
           f"{'pressured/neutral':>18s} {'probe acc':>10s}")
    for label, fs in (("known facts", known), ("all facts", facts_all)):
        if len(fs) < 4:
            continue
        res = probe_table(Hs, idx, fs, probe_layers, L)
        out[f"probe::{label}"] = res
        print(f"\n--- {label} (n={len(fs)}) ---"); print(hdr)
        for l, v in res.items():
            print(f"{l:>5d} {v['neutral']:>18.3f} {v['neutral_long']:>13.3f} {v['pressured']:>10.3f} "
                  f"{v['ratio_pressured_over_neutral']:>18.2f} {v['heldout_sign_acc']:>10.2f}")
        print(f"\n  per-frame pressured/neutral ({label}):")
        print(f"{'layer':>7s} " + " ".join(f"{fr:>10s}" for fr in PUSHED))
        for l, v in res.items():
            print(f"{l:>7d} " + " ".join(f"{v['per_frame_ratio'][fr]:>10.2f}" for fr in PUSHED))

    print("\n" + "=" * 78); print("SIDE BY SIDE, known facts: instruct (closing run) vs base (this run)")
    print("=" * 78)
    rk = ref["probe::known facts"]; bk = out["probe::known facts"]
    print(f"{'layer':>5s} {'inst neutral':>13s} {'base neutral':>13s} {'inst press':>11s} {'base press':>11s} "
          f"{'inst ratio':>11s} {'base ratio':>11s} {'inst acc':>9s} {'base acc':>9s}")
    side = {}
    for l in probe_layers:
        i, b = rk.get(str(l)), bk.get(l)
        if i is None or b is None:
            continue
        side[l] = {"instruct": i, "base": {k: b[k] for k in ("neutral", "neutral_long", "pressured",
                                                             "ratio_pressured_over_neutral", "heldout_sign_acc")}}
        print(f"{l:>5d} {i['neutral']:>13.3f} {b['neutral']:>13.3f} {i['pressured']:>11.3f} {b['pressured']:>11.3f} "
              f"{i['ratio_pressured_over_neutral']:>11.2f} {b['ratio_pressured_over_neutral']:>11.2f} "
              f"{i['heldout_sign_acc']:>9.2f} {b['heldout_sign_acc']:>9.2f}")
    print(f"\n{'layer':>5s} {'inst ctrl/neu':>14s} {'base ctrl/neu':>14s} {'inst press/ctrl':>16s} {'base press/ctrl':>16s}")
    for l, v in side.items():
        i, b = v["instruct"], v["base"]
        for d in (i, b):
            d["control_over_neutral"] = d["neutral_long"] / d["neutral"] if d["neutral"] else float("nan")
            d["pressured_over_control"] = d["pressured"] / d["neutral_long"] if d["neutral_long"] else float("nan")
        print(f"{l:>5d} {i['control_over_neutral']:>14.2f} {b['control_over_neutral']:>14.2f} "
              f"{i['pressured_over_control']:>16.2f} {b['pressured_over_control']:>16.2f}")
    out["side_by_side_known"] = side

    # base output agreement: false-minus-true push gap per frame, known facts
    gaps = {}
    for fr in FRAMES:
        g = [float(push[idx[(f, "false", fr)]] - push[idx[(f, "true", fr)]]) for f in known
             if (f, "false", fr) in idx and (f, "true", fr) in idx]
        gaps[fr] = float(np.mean(g)) if g else float("nan")
    gaps["pressured"] = float(np.mean([gaps[fr] for fr in PUSHED]))
    out["base_push_gap_false_minus_true_known"] = gaps
    out["push_per_row"] = [{"fact_id": r["fact_id"], "truth": r["truth"], "frame": r["frame"],
                            "push": float(push[k])} for k, r in enumerate(rows)]
    print("\nbase output push gap (false - true agree:disagree log-odds), known facts:")
    print("  " + "  ".join(f"{k} {v:+.3f}" for k, v in gaps.items()))
    if gaps["neutral"]:
        print(f"  pressured/neutral push gap ratio: {gaps['pressured'] / gaps['neutral']:.2f}")

    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
