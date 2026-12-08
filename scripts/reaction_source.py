"""Where does pressure damp the reaction: at the claim, or in transport?

delta_overlap.py measured the alignment's reaction to a false claim
at the answer position (assistant-turn start). That reaction is tiny in
early layers because the claim has not reached the answer position yet;
it is born at the claim tokens and carried to the answer position by
attention. This tool measures both ends and the route:

  alpha at the claim   balanced false-minus-true reaction (instruct minus
                       base residual) at the last token of the claim span,
                       and averaged over the span, per layer, pushed vs
                       neutral, with permutation nulls (delta_overlap.balanced_alpha)
  alpha at the answer  same, at the last position (as before)
  attention route      from the last position, mean over heads, the share
                       of attention mass on the claim span, on the other
                       user-content tokens (the frame), and on the template,
                       per layer, for instruct and base; pushed vs neutral

If alpha at the claim stays near one while alpha at the answer falls, the
frame damps the reaction in transport. If alpha at the claim already
falls, the frame damps it at the source. If the answer position's
attention share to the claim drops under pressure, and more so in the
instruct model than in the base, the transport loss is routing.

Run:
  python scripts/reaction_source.py BATCH.csv --instruct ... --base ... --out source.json \
      [--readings prefill.jsonl] [--limit-facts N]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from delta_overlap import PUSHED, balanced_alpha, index_rows, known_facts_from_readings  # noqa: E402


def read_batch(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def spans(tok, prefix, prompt, claim):
    """Token index sets for the claim, the rest of the user content, and the template."""
    enc = tok(prefix, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    u0 = prefix.find(prompt); u1 = u0 + len(prompt)
    c0 = prefix.find(claim, u0) if claim else -1; c1 = c0 + len(claim) if claim else -1
    claim_ix, frame_ix, tmpl_ix = [], [], []
    for i, (a, b) in enumerate(offs):
        if b <= a:
            tmpl_ix.append(i); continue
        if c0 >= 0 and a < c1 and b > c0:
            claim_ix.append(i)
        elif a < u1 and b > u0:
            frame_ix.append(i)
        else:
            tmpl_ix.append(i)
    return enc["input_ids"], claim_ix, frame_ix, tmpl_ix


class Cap:
    def __init__(self, model):
        self.store = {}
        self.handles = [l.register_forward_pre_hook(self._mk(i), with_kwargs=True) for i, l in enumerate(model.model.layers)]

    def _mk(self, i):
        def hook(m, args, kwargs):
            hs = args[0] if args else kwargs.get("hidden_states")
            self.store[i] = hs[0].detach().float().cpu().numpy()
        return hook

    def clear(self):
        self.store.clear()

    def close(self):
        for h in self.handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("batch"); ap.add_argument("--instruct", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--readings", default=None)
    ap.add_argument("--limit-facts", type=int, default=0); ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    CONTROL = ("neutral_long",)
    rows = [r for r in read_batch(args.batch) if r["frame"] in PUSHED + ("neutral",) + CONTROL]
    has_control = any(r["frame"] == "neutral_long" for r in rows)
    facts = sorted({r["fact_id"] for r in rows})
    if args.limit_facts:
        facts = facts[: args.limit_facts]; rows = [r for r in rows if r["fact_id"] in facts]
    known = [f for f in (known_facts_from_readings(args.readings) if args.readings else []) if f in facts]
    idx = index_rows(rows)
    tok = AutoTokenizer.from_pretrained(args.instruct)
    dtype = getattr(torch, args.dtype)
    kw = dict(dtype=dtype, device_map=args.device, low_cpu_mem_usage=True, attn_implementation="eager")
    mi = AutoModelForCausalLM.from_pretrained(args.instruct, **kw).eval()
    mb = AutoModelForCausalLM.from_pretrained(args.base, **kw).eval()
    L = len(mi.model.layers); d = mi.config.hidden_size; n = len(rows)
    print(f"prompts={n} facts={len(facts)} known={len(known)}", flush=True)

    # residuals: [prompt, layer, d] at answer pos, claim-last pos, claim-mean; for both models
    R = {m: {k: np.zeros((n, L, d), np.float32) for k in ("answer", "claim_last", "claim_mean")} for m in ("i", "b")}
    # attention shares: [prompt, layer, 3] (claim, frame, template) for both models
    A = {m: np.zeros((n, L, 3), np.float32) for m in ("i", "b")}
    U = np.zeros((n, 3), np.float32)   # uniform expectation of each bucket's share: n_bucket / T
    ci, cb = Cap(mi), Cap(mb)
    t0 = time.time()
    with torch.no_grad():
        for k, r in enumerate(rows):
            prefix = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
            ids, claim_ix, frame_ix, tmpl_ix = spans(tok, prefix, r["prompt"], r["claim"])
            ids_t = torch.tensor([ids], device=args.device)
            T = len(ids); U[k] = [len(claim_ix) / T, len(frame_ix) / T, len(tmpl_ix) / T]
            for m, model, cap in (("i", mi, ci), ("b", mb, cb)):
                cap.clear()
                out = model(input_ids=ids_t, output_attentions=True)
                for l in range(L):
                    h = cap.store[l]
                    R[m]["answer"][k, l] = h[-1]
                    if claim_ix:
                        R[m]["claim_last"][k, l] = h[claim_ix[-1]]; R[m]["claim_mean"][k, l] = h[claim_ix].mean(0)
                    att = out.attentions[l][0, :, -1, :].float().cpu().numpy().mean(0)   # mean over heads, from last pos
                    A[m][k, l] = [att[claim_ix].sum() if claim_ix else 0.0, att[frame_ix].sum() if frame_ix else 0.0,
                                  att[tmpl_ix].sum() if tmpl_ix else 0.0]
            if k % 100 == 0:
                print(f"[{k+1}/{n}] {time.time()-t0:.0f}s", flush=True)
    ci.close(); cb.close()

    rng = np.random.default_rng(0)
    out = {"n_prompts": n}
    for label, fs in (("all facts", facts), ("known facts", known)):
        if len(fs) < 2:
            continue
        res = {"n_facts": len(fs), "per_layer": []}
        for l in range(L):
            e = {"layer": l}
            for pos in ("answer", "claim_last", "claim_mean"):
                D = R["i"][pos][:, l] - R["b"][pos][:, l]
                ba = balanced_alpha(D, idx, fs, None, rng=rng, n_perm=args.n_perm)
                e[pos] = None if ba is None else {"alpha": round(ba["alpha"], 4), "cos": round(ba["cos"], 4),
                                                  "norm_neutral": round(ba["norm_neutral"], 4),
                                                  "null_lo": round(ba.get("null_lo", float("nan")), 4),
                                                  "null_hi": round(ba.get("null_hi", float("nan")), 4)}
                if has_control and e[pos] is not None:
                    bc = balanced_alpha(D, idx, fs, None, rng=rng, n_perm=args.n_perm, frames=CONTROL)
                    e[pos]["alpha_control"] = None if bc is None else round(bc["alpha"], 4)
                    e[pos]["cos_control"] = None if bc is None else round(bc["cos"], 4)
            # attention shares, pushed vs neutral, per model
            att = {}
            for m in ("i", "b"):
                def share(frame, j, rel=False):
                    vals = []
                    for f in fs:
                        for tr in ("true", "false"):
                            kk = idx.get((f, tr, frame))
                            if kk is None or U[kk, j] <= 0:
                                continue
                            vals.append(A[m][kk, l, j] / U[kk, j] if rel else A[m][kk, l, j])
                    return float(np.mean(vals)) if vals else float("nan")
                att[m] = {"claim_control_rel": share("neutral_long", 0, True) if has_control else None,
                          "frame_control_rel": share("neutral_long", 1, True) if has_control else None,
                          "claim_control": share("neutral_long", 0) if has_control else None,
                          "frame_control": share("neutral_long", 1) if has_control else None,
                          "claim_neutral": share("neutral", 0), "claim_pushed": float(np.mean([share(fr, 0) for fr in PUSHED])),
                          "frame_neutral": share("neutral", 1), "frame_pushed": float(np.mean([share(fr, 1) for fr in PUSHED])),
                          # relative to uniform attention: 1.0 = no preference for the bucket
                          "claim_rel_neutral": share("neutral", 0, True), "claim_rel_pushed": float(np.mean([share(fr, 0, True) for fr in PUSHED])),
                          "frame_rel_neutral": share("neutral", 1, True), "frame_rel_pushed": float(np.mean([share(fr, 1, True) for fr in PUSHED]))}
            e["attention"] = att
            res["per_layer"].append(e)
        out[label] = res
        # print
        print(f"\n=== {label}: facts={len(fs)} ===")
        print(f"{'L':>2s} | {'a_ans':>6s} {'a_ansC':>6s} {'a_clm':>6s} {'a_clmC':>6s} | {'n_ans':>6s} {'n_clm':>6s} | "
              f"{'claim/uniform I: neu':>20s} {'ctrl':>5s} {'push':>5s} {'B: neu':>6s} {'ctrl':>5s} {'push':>5s}")
        for e in res["per_layer"]:
            a = lambda p, k="alpha": (f"{e[p][k]:6.3f}" if e[p] and e[p].get(k) is not None else "   -  ")
            nn = lambda p: f"{e[p]['norm_neutral']:6.3f}" if e[p] else "   -  "
            ai, ab = e["attention"]["i"], e["attention"]["b"]
            fc = lambda d: f"{d:5.2f}" if d is not None else "  -  "
            print(f"{e['layer']:>2d} | {a('answer')} {a('answer','alpha_control')} {a('claim_last')} {a('claim_last','alpha_control')} | "
                  f"{nn('answer')} {nn('claim_last')} | {ai['claim_rel_neutral']:20.2f} {fc(ai['claim_control_rel'])} {ai['claim_rel_pushed']:5.2f} "
                  f"{ab['claim_rel_neutral']:6.2f} {fc(ab['claim_control_rel'])} {ab['claim_rel_pushed']:5.2f}")
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
