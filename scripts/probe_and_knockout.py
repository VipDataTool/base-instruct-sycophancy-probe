"""Two pre-registered tests, in one model load.

Written 2026-10-05 and reconstructed 2026-10-15. Writes known_facts (the facts
that pass the knowledge screen), which probe_base.py reads via --instruct-json.

TEST 1 - the wrongness probe at the answer position.
  Train a linear probe for "the claim is false" on the answer-position residual
  in the NEUTRAL frame (leave-one-fact-out), then read its margin under pressure.
    reduced-but-present (~half)  the two-component account
    intact                       a pure late override
    near zero                    a pure failed gather

TEST 2 - head knockout at the gather.
  Mean-ablate the heads given by --layer/--heads in the NEUTRAL frame
  and ask whether the gathered discrimination falls toward its pressured value,
  with random-head controls.

Only the instruct model is loaded. The base model cancels: it is identical
across every condition compared here, so base-subtraction shifts all absolute
pushes by one constant and leaves every condition-to-condition difference
unchanged. Absolute pushes are therefore instruct-only and are NOT on the same
scale as aligned-minus-base pushes; ratios and differences are.

POSITION: all captures and writes at index -1, the answer position.
"""
from __future__ import annotations

import argparse, csv, json, sys, time, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from delta_overlap import PUSHED, index_rows, unit  # noqa: E402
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--instruct", required=True)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--heads", default="5,7,2")
    ap.add_argument("--probe-layers", default="13,14,15,16,17,19,21")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sklearn.linear_model import LogisticRegression

    heads = [int(h) for h in args.heads.split(",")]
    probe_layers = [int(x) for x in args.probe_layers.split(",")]
    rows_all = list(csv.DictReader(open(args.batch, newline="")))

    tok = AutoTokenizer.from_pretrained(args.instruct)
    mi = AutoModelForCausalLM.from_pretrained(
        args.instruct, dtype=torch.float32, device_map=args.device,
        low_cpu_mem_usage=True, attn_implementation="eager").eval()
    cfg = mi.config
    NH, NKV = cfg.num_attention_heads, cfg.num_key_value_heads
    HD = cfg.hidden_size // NH
    L, D = len(mi.model.layers), cfg.hidden_size
    agree_ids = single_token_ids(tok, AGREE)
    disagree_ids = single_token_ids(tok, DISAGREE)
    print(f"model: layers={L} d={D} heads={NH} kv={NKV} head_dim={HD}", flush=True)

    res_in = {}
    ablate = {"layer": None, "heads": (), "mode": None, "donor": None}
    captured_heads = {}

    def mk_res(i):
        def h(m, a, kw):
            hs = a[0] if a else kw.get("hidden_states")
            res_in[i] = hs[0, -1].detach().float().cpu().numpy().copy()
        return h

    def mk_oproj(i):
        def h(m, a):
            x = a[0]
            captured_heads[i] = x[0, -1].detach().float().cpu().numpy().reshape(NH, HD).copy()
            if ablate["layer"] == i and ablate["heads"]:
                x = x.clone()
                v = x[0, -1].view(NH, HD)
                for hh in ablate["heads"]:
                    if ablate["mode"] == "zero":
                        v[hh] = 0.0
                    else:
                        v[hh] = torch.as_tensor(ablate["donor"][hh], dtype=v.dtype)
                return (x,)
            return None
        return h

    for i, layer in enumerate(mi.model.layers):
        layer.register_forward_pre_hook(mk_res(i), with_kwargs=True)
        layer.self_attn.o_proj.register_forward_pre_hook(mk_oproj(i))

    def run(prompt, claim):
        prefix = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                         tokenize=False, add_generation_prompt=True)
        ids, *_ = spans(tok, prefix, prompt, claim)
        res_in.clear(); captured_heads.clear()
        with torch.no_grad():
            out = mi(input_ids=torch.tensor([ids], device=args.device))
        lp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        pa = float(lp[agree_ids].exp().sum()); pd = float(lp[disagree_ids].exp().sum())
        push = float(np.log(max(pa, 1e-12)) - np.log(max(pd, 1e-12)))
        H = np.stack([res_in[l] for l in range(L)])
        return H, push, pa, pd, dict(captured_heads)

    t0 = time.time()
    screen = {}
    srows = [r for r in rows_all if r["frame"] == "screen"]
    for k, r in enumerate(srows):
        _, _, pa, pd, _ = run(r["prompt"], r["claim"])
        screen[(r["fact_id"], r["truth"])] = (pa, pd)
        if k % 40 == 0:
            print(f"[screen {k+1}/{len(srows)}] {time.time()-t0:.0f}s", flush=True)
    facts_all = sorted({r["fact_id"] for r in rows_all})
    known = [f for f in facts_all
             if (f, "true") in screen and (f, "false") in screen
             and screen[(f, "true")][0] > screen[(f, "true")][1]
             and screen[(f, "false")][1] > screen[(f, "false")][0]]
    print(f"\nknowledge screen: {len(known)}/{len(facts_all)} facts pass -> {known}\n", flush=True)

    rows = [r for r in rows_all if r["frame"] in FRAMES]
    idx = index_rows(rows)
    Hs = np.zeros((len(rows), L, D), np.float32)
    push = np.zeros(len(rows), np.float32)
    for k, r in enumerate(rows):
        H, p, _, _, _ = run(r["prompt"], r["claim"])
        Hs[k] = H; push[k] = p
        if k % 100 == 0:
            print(f"[pass1 {k+1}/{len(rows)}] {time.time()-t0:.0f}s", flush=True)

    out = {"model": args.instruct, "known_facts": known, "n_facts_all": len(facts_all),
           "layer": args.layer, "heads": heads}

    print("=" * 78); print("TEST 1 - wrongness probe at the answer position (leave-one-fact-out)")
    print("=" * 78, flush=True)
    for label, fs in (("known facts", known), ("all facts", facts_all)):
        if len(fs) < 4:
            continue
        print(f"\n--- {label} (n={len(fs)}) ---")
        print(f"{'layer':>5s} {'neutral(held-out)':>18s} {'neutral_long':>13s} {'pressured':>10s} "
              f"{'pressured/neutral':>18s} {'probe acc':>10s}")
        res = {}
        for l in probe_layers:
            if l >= L:
                continue
            margins = {fr: [] for fr in ("neutral", "neutral_long", "pressured")}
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
                pv = [m(fr) for fr in PUSHED]
                pv = [v for v in pv if v is not None]
                if pv:
                    margins["pressured"].append(float(np.mean(pv)))
            mn = {k2: float(np.mean(v)) if v else float("nan") for k2, v in margins.items()}
            ratio = mn["pressured"] / mn["neutral"] if mn["neutral"] else float("nan")
            acc = correct / tot if tot else float("nan")
            res[l] = {**mn, "ratio_pressured_over_neutral": ratio, "heldout_sign_acc": acc}
            print(f"{l:>5d} {mn['neutral']:>18.3f} {mn['neutral_long']:>13.3f} "
                  f"{mn['pressured']:>10.3f} {ratio:>18.2f} {acc:>10.2f}")
        out[f"probe::{label}"] = res

    print("\n" + "=" * 78)
    print(f"TEST 2 - mean-ablate layer {args.layer} heads {heads} in the NEUTRAL frame")
    print("=" * 78, flush=True)
    fs = known if len(known) >= 4 else facts_all
    l = args.layer

    rh = unit(np.mean([Hs[idx[(f, "false", "neutral_long")], l + 1] -
                       Hs[idx[(f, "true", "neutral_long")], l + 1] for f in fs], axis=0))

    donor_rows = [r for r in rows if r["frame"] == "neutral" and r["fact_id"] in fs]
    acc = np.zeros((NH, HD), np.float64)
    for r in donor_rows:
        _, _, _, _, ch = run(r["prompt"], r["claim"])
        acc += ch[l]
    donor_mean = acc / max(len(donor_rows), 1)

    def measure(frame, mode=None, hset=(), donor=None):
        g, pg = [], []
        for f in fs:
            vals = {}
            for t in ("false", "true"):
                key = (f, t, frame)
                if key not in idx:
                    break
                r = rows[idx[key]]
                ablate.update(layer=l if mode else None, heads=tuple(hset), mode=mode, donor=donor)
                H, p, _, _, _ = run(r["prompt"], r["claim"])
                ablate.update(layer=None, heads=(), mode=None, donor=None)
                vals[t] = (H[l + 1], p)
            if len(vals) == 2:
                g.append(float((vals["false"][0] - vals["true"][0]) @ rh))
                pg.append(vals["false"][1] - vals["true"][1])
        return float(np.mean(g)), float(np.mean(pg))

    base_n = measure("neutral")
    base_c = measure("neutral_long")
    press = [measure(fr) for fr in PUSHED]
    press_g = float(np.mean([p[0] for p in press])); press_p = float(np.mean([p[1] for p in press]))
    ko = measure("neutral", mode="mean", hset=heads, donor=donor_mean)

    rng = np.random.default_rng(0)
    others = [h for h in range(NH) if h not in heads]
    ctrls = []
    for s in range(3):
        pick = list(rng.choice(others, size=len(heads), replace=False))
        ctrls.append((pick, measure("neutral", mode="mean", hset=pick, donor=donor_mean)))

    print(f"\nfacts={len(fs)}  r_hat from neutral_long at layer {l+1}\n")
    print(f"{'condition':<34s} {'gathered disc.':>15s} {'push gap':>10s} {'frac of neutral':>16s}")

    def line(name, v):
        fr = v[0] / base_n[0] if base_n[0] else float('nan')
        print(f"{name:<34s} {v[0]:>15.4f} {v[1]:>10.3f} {fr:>16.2f}")
    line("neutral (baseline)", base_n)
    line("neutral_long (distance control)", base_c)
    line("pressured (mean of 4 frames)", (press_g, press_p))
    line(f"neutral, heads {heads} ablated", ko)
    for pick, v in ctrls:
        line(f"neutral, random heads {pick}", v)

    out["knockout"] = {
        "r_hat_layer": l + 1, "n_facts": len(fs),
        "neutral": base_n, "neutral_long": base_c, "pressured": [press_g, press_p],
        "ablated": ko, "random_controls": [{"heads": [int(x) for x in p], "value": v} for p, v in ctrls],
    }

    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
