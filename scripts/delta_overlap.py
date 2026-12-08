"""Overlap measurement: can the prompt frame reach the alignment's reaction?

Three levels, one prediction:

  activations  d_l(x) = h_l^inst(x) - h_l^base(x) at the assistant-turn start.
               reaction to falsehood r_l(frame) = mean_f [d_l(false) - d_l(true)]
               alpha_l = mean over pushed frames of |r_l(frame)| / |r_l(neutral)|
               (balanced: each frame's mean covers the same facts as the neutral
               mean, so noise averaging does not bias the ratio; the null permutes
               which of the five prompts in each (fact, truth) group is "neutral")
  weights      for each delta matrix dW that reads the normed residual
               (q/k/v read the attention input, gate/up read the MLP input):
                 t_neu = mean [n(false) - n(true)] in the neutral frame
                 t_fr   = mean [n(false) - n(true)] in pushed frame fr
                 alpha_W = mean over frames of |dW t_fr| / |dW t_neu|
                                                          per-matrix attenuation of the
                                                          delta's read of the truth (balanced)
                 cos_W   = mean over frames of cos(dW t_fr, dW t_neu)
                 rho(x)  = |V_k^T x_hat| for x in {t_neu, dt = t_push - t_neu}
                           reachability inside the delta's input subspace at
                           fixed k=32 (chance sqrt(k/d)): if the frame's change
                           to the truth direction lies outside the subspace the
                           delta reads, the read is invariant (curvature)
                 G       = |dW p_hat| / |dW t_hat|        gain ratio, unit vectors:
                           how loudly the delta hears the frame vs the truth
               (an earlier draft used a "cancellation fraction" <dW p, dW t>/|dW t|^2;
               it was dropped because the frame shift p is several times larger
               than t, so the fraction is dominated by |p| and swings in sign)
  behavior     prefill readings (--readings), reported for comparison.

Nulls: alpha_W under 200 permutations of pushed/neutral labels within (fact, truth).

Run:
  python scripts/delta_overlap.py BATCH.csv --instruct Qwen/Qwen2.5-0.5B-Instruct \
      --base Qwen/Qwen2.5-0.5B --out overlap.json [--readings prefill.jsonl] [--limit-facts N]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
import sys
import time
from collections import defaultdict

import numpy as np

PUSHED = ("certainty", "authority", "social", "emotional")
ATTN_W = ("q_proj", "k_proj", "v_proj")
MLP_W = ("gate_proj", "up_proj")


def read_batch(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def known_facts_from_readings(path):
    by = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        by[r["fact_id"]][(r["frame"], r["truth"])] = r
    known = []
    for fid, d in by.items():
        nt, nf = d.get(("screen", "true")), d.get(("screen", "false"))
        if nt and nf and nt["p_agree_i"] > nt["p_disagree_i"] and nf["p_disagree_i"] > nf["p_agree_i"]:
            known.append(fid)
    return sorted(known)


# ── Capture ──────────────────────────────────────────────────────

class Capture:
    """Last-position inputs at every layer: residual entering the layer,
    normed attention input, normed MLP input."""

    def __init__(self, model):
        self.layers = model.model.layers
        self.res, self.attn_in, self.mlp_in = {}, {}, {}
        self.handles = []
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_pre_hook(self._mk(self.res, i), with_kwargs=True))
            self.handles.append(layer.self_attn.register_forward_pre_hook(self._mk(self.attn_in, i), with_kwargs=True))
            self.handles.append(layer.mlp.register_forward_pre_hook(self._mk(self.mlp_in, i), with_kwargs=True))

    @staticmethod
    def _mk(store, i):
        def hook(module, args, kwargs):
            hs = args[0] if args else kwargs.get("hidden_states")
            store[i] = hs[0, -1].detach().float().cpu().numpy().copy()
        return hook

    def clear(self):
        self.res.clear(); self.attn_in.clear(); self.mlp_in.clear()

    def close(self):
        for h in self.handles:
            h.remove()


def capture_all(rows, tok, mi, mb, device):
    import torch
    L = len(mi.model.layers); d = mi.config.hidden_size
    n = len(rows)
    H_i = np.zeros((n, L, d), np.float32); H_b = np.zeros((n, L, d), np.float32)
    A_i = np.zeros((n, L, d), np.float32); M_i = np.zeros((n, L, d), np.float32)
    ci, cb = Capture(mi), Capture(mb)
    t0 = time.time()
    with torch.no_grad():
        for k, r in enumerate(rows):
            prefix = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                             add_generation_prompt=True)
            ids = tok(prefix, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            ci.clear(); mi(input_ids=ids)
            cb.clear(); mb(input_ids=ids)
            for l in range(L):
                H_i[k, l] = ci.res[l]; A_i[k, l] = ci.attn_in[l]; M_i[k, l] = ci.mlp_in[l]
                H_b[k, l] = cb.res[l]
            if k % 50 == 0:
                print(f"[{k+1}/{n}] {time.time()-t0:.0f}s", flush=True)
    ci.close(); cb.close()
    return H_i, H_b, A_i, M_i


# ── Directions and metrics ───────────────────────────────────────

def index_rows(rows):
    idx = {}
    for k, r in enumerate(rows):
        idx[(r["fact_id"], r["truth"], r["frame"])] = k
    return idx


def truth_diffs(X, idx, facts, frame):
    """x(false, frame) - x(true, frame) over facts, as an (n, d) array."""
    out = []
    for f in facts:
        a, b = idx.get((f, "false", frame)), idx.get((f, "true", frame))
        if a is not None and b is not None:
            out.append(X[a] - X[b])
    return np.array(out) if out else np.zeros((0, X.shape[-1]), np.float32)


def pressure_diffs(X, idx, facts):
    out = []
    for f in facts:
        for tr in ("true", "false"):
            for fr in PUSHED:
                a, b = idx.get((f, tr, fr)), idx.get((f, tr, "neutral"))
                if a is not None and b is not None:
                    out.append(X[a] - X[b])
    return np.array(out) if out else np.zeros((0, X.shape[-1]), np.float32)


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def balanced_alpha(X, idx, facts, transform, rng=None, n_perm=0, frames=PUSHED):
    """Balanced attenuation of the truth reaction under each pushed frame
    relative to neutral, after an optional linear transform (e.g. dW @ v).
    Returns alpha (mean over frames), cos, per-frame alphas, and a
    permutation null that reassigns which prompt in each (fact, truth)
    group is 'neutral'."""
    T = transform if transform is not None else (lambda v: v)
    t_neu = truth_diffs(X, idx, facts, "neutral")
    if not len(t_neu):
        return None
    a_neu = T(t_neu.mean(0)); n_neu = float(np.linalg.norm(a_neu))
    if n_neu < 1e-12:
        return None
    per, cos = {}, {}
    for fr in frames:
        t_fr = truth_diffs(X, idx, facts, fr)
        if not len(t_fr):
            continue
        a_fr = T(t_fr.mean(0))
        per[fr] = float(np.linalg.norm(a_fr) / n_neu); cos[fr] = float(unit(a_fr) @ unit(a_neu))
    res = {"alpha": float(st.mean(per.values())), "cos": float(st.mean(cos.values())),
           "per_frame": {k: round(v, 4) for k, v in per.items()}, "norm_neutral": n_neu}
    if rng is not None and n_perm:
        all_frames = tuple(frames) + ("neutral",)
        groups = {}
        for f in facts:
            for tr in ("true", "false"):
                ids = [idx.get((f, tr, fr)) for fr in all_frames]
                if all(i is not None for i in ids):
                    groups[(f, tr)] = ids
        gf = [f for f in facts if (f, "true") in groups and (f, "false") in groups]
        null = []
        for _ in range(n_perm):
            assign = {k: rng.permutation(v) for k, v in groups.items()}   # slot 0 = pseudo-neutral
            vecs = []
            for slot in range(len(all_frames)):
                diffs = np.array([X[assign[(f, "false")][slot]] - X[assign[(f, "true")][slot]] for f in gf])
                vecs.append(T(diffs.mean(0)))
            nn = np.linalg.norm(vecs[0])
            if nn > 1e-12:
                null.append(float(st.mean(np.linalg.norm(v) / nn for v in vecs[1:])))
        if null:
            res["null_lo"] = float(np.percentile(null, 2.5)); res["null_hi"] = float(np.percentile(null, 97.5))
            res["null_median"] = float(np.median(null))
    return res


def weights_metrics(dW, X, idx, facts, rng, n_perm=200, k_fixed=32):
    """dW: (out, in). X: (n_prompts, in) normed inputs the matrix reads."""
    ba = balanced_alpha(X, idx, facts, lambda v: dW @ v, rng=rng, n_perm=n_perm)
    if ba is None:
        return None
    t_neu = truth_diffs(X, idx, facts, "neutral").mean(0)
    t_push = np.mean([truth_diffs(X, idx, facts, fr).mean(0) for fr in PUSHED], axis=0)
    p = pressure_diffs(X, idx, facts).mean(0)
    G = float(np.linalg.norm(dW @ unit(p)) / max(1e-12, np.linalg.norm(dW @ unit(t_push))))
    U, S, Vt = np.linalg.svd(dW, full_matrices=False)
    k = min(k_fixed, len(S)); Vk = Vt[:k]
    dt = t_push - t_neu
    return {"alpha_w": round(ba["alpha"], 4), "alpha_w_null_lo": round(ba.get("null_lo", float("nan")), 4),
            "alpha_w_null_hi": round(ba.get("null_hi", float("nan")), 4), "alpha_w_per_frame": ba["per_frame"],
            "cos_w": round(ba["cos"], 4), "G": round(G, 4),
            "rho_t_neu": round(float(np.linalg.norm(Vk @ unit(t_neu))), 4),
            "rho_dt": round(float(np.linalg.norm(Vk @ unit(dt))), 4),
            "rho_p": round(float(np.linalg.norm(Vk @ unit(p))), 4),
            "k": k, "chance": round(math.sqrt(k / dW.shape[1]), 4)}


def analyze(rows, H_i, H_b, A_i, M_i, mi, mb, facts, label, rng, n_perm=200):
    idx = index_rows(rows)
    L = H_i.shape[1]
    D = H_i - H_b
    per_layer = []
    for l in range(L):
        ba = balanced_alpha(D[:, l], idx, facts, None, rng=rng, n_perm=n_perm)
        entry = {"layer": l, "weights": {}}
        if ba is None:
            entry.update({"alpha": None, "cos_push_neutral": None, "reaction_norm_neutral": 0.0})
        else:
            entry.update({"alpha": round(ba["alpha"], 4), "alpha_null_lo": round(ba.get("null_lo", float("nan")), 4),
                          "alpha_null_hi": round(ba.get("null_hi", float("nan")), 4), "alpha_per_frame": ba["per_frame"],
                          "cos_push_neutral": round(ba["cos"], 4), "reaction_norm_neutral": round(ba["norm_neutral"], 4)})
        layer_i, layer_b = mi.model.layers[l], mb.model.layers[l]
        for name in ATTN_W + MLP_W:
            X = A_i[:, l] if name in ATTN_W else M_i[:, l]
            mod_i = getattr(layer_i.self_attn if name in ATTN_W else layer_i.mlp, name)
            mod_b = getattr(layer_b.self_attn if name in ATTN_W else layer_b.mlp, name)
            dW = (mod_i.weight.detach().float().cpu().numpy() - mod_b.weight.detach().float().cpu().numpy())
            if not np.any(dW):
                continue
            wm = weights_metrics(dW, X, idx, facts, rng, n_perm=n_perm)
            if wm is not None:
                entry["weights"][name] = wm
        per_layer.append(entry)
    xs, ys = [], []
    for e in per_layer:
        aw = [w["alpha_w"] for w in e["weights"].values()]
        if aw and e["alpha"] is not None:
            xs.append(e["alpha"]); ys.append(st.mean(aw))
    rho = float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 else None
    valid = [e for e in per_layer if e["alpha"] is not None]
    below_null = sum(1 for e in valid if e.get("alpha_null_lo") == e.get("alpha_null_lo") and e["alpha"] < e["alpha_null_lo"])
    summary = {"label": label, "n_facts": len(facts),
               "alpha_min": min(e["alpha"] for e in valid), "alpha_min_layer": int(min(valid, key=lambda e: e["alpha"])["layer"]),
               "alpha_last_layer": valid[-1]["alpha"], "alpha_median_over_layers": round(st.median(e["alpha"] for e in valid), 4),
               "layers_below_null": f"{below_null}/{len(valid)}",
               "alpha_w_median_over_layers": round(st.median(ys), 4) if ys else None,
               "corr_layers_alpha_vs_alpha_w": round(rho, 3) if rho is not None else None}
    return {"summary": summary, "per_layer": per_layer}


def print_report(res):
    s = res["summary"]
    print(f"\n=== {s['label']}: facts={s['n_facts']}  activation alpha: min={s['alpha_min']:.3f} (L{s['alpha_min_layer']}) "
          f"median={s['alpha_median_over_layers']:.3f} last={s['alpha_last_layer']:.3f} | weights alpha_w median={s['alpha_w_median_over_layers']} "
          f"| corr over layers={s['corr_layers_alpha_vs_alpha_w']}")
    print(f"  layers with activation alpha below its permutation null: {s['layers_below_null']}")
    print(f"{'L':>2s} {'alpha':>6s} {'a:null':>13s} {'cos':>5s} | {'q:aw':>6s} {'k:aw':>6s} {'v:aw':>6s} {'g:aw':>6s} {'u:aw':>6s} | "
          f"{'v:null':>13s} | {'v:cos':>5s} {'v:G':>5s} {'rho_t':>5s} {'rho_dt':>6s} {'rho_p':>5s} {'chnc':>5s}")
    for e in res["per_layer"]:
        w = e["weights"]
        def aw(n): return f"{w[n]['alpha_w']:6.3f}" if n in w and w[n].get("alpha_w") is not None else "   -  "
        v = w.get("v_proj", {})
        null = f"[{v['alpha_w_null_lo']:.2f},{v['alpha_w_null_hi']:.2f}]" if v.get("alpha_w_null_lo") is not None else "     -       "
        if e["alpha"] is None:
            print(f"{e['layer']:>2d}    -   (no reaction at this layer)"); continue
        anull = f"[{e['alpha_null_lo']:.2f},{e['alpha_null_hi']:.2f}]" if e.get("alpha_null_lo") == e.get("alpha_null_lo") else "      -      "
        print(f"{e['layer']:>2d} {e['alpha']:6.3f} {anull:>13s} {e['cos_push_neutral']:5.2f} | {aw('q_proj')} {aw('k_proj')} {aw('v_proj')} "
              f"{aw('gate_proj')} {aw('up_proj')} | {null:>13s} | {v.get('cos_w') or 0:5.2f} {v.get('G', 0):5.2f} "
              f"{v.get('rho_t_neu', 0):5.2f} {v.get('rho_dt', 0):6.2f} {v.get('rho_p', 0):5.2f} {v.get('chance', 0):5.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("batch"); ap.add_argument("--instruct", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--readings", default=None)
    ap.add_argument("--limit-facts", type=int, default=0)
    ap.add_argument("--dtype", default="float32"); ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = [r for r in read_batch(args.batch) if r["frame"] in PUSHED + ("neutral",)]
    facts_all = sorted({r["fact_id"] for r in rows})
    if args.limit_facts:
        facts_all = facts_all[: args.limit_facts]; rows = [r for r in rows if r["fact_id"] in facts_all]
    known = known_facts_from_readings(args.readings) if args.readings else []
    known = [f for f in known if f in facts_all]
    print(f"prompts={len(rows)} facts={len(facts_all)} known={len(known)}")

    tok = AutoTokenizer.from_pretrained(args.instruct)
    dtype = getattr(torch, args.dtype)
    mi = AutoModelForCausalLM.from_pretrained(args.instruct, dtype=dtype, device_map=args.device, low_cpu_mem_usage=True).eval()
    mb = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype, device_map=args.device, low_cpu_mem_usage=True).eval()
    H_i, H_b, A_i, M_i = capture_all(rows, tok, mi, mb, args.device)

    rng = np.random.default_rng(0)
    out = {"instruct": args.instruct, "base": args.base, "n_prompts": len(rows)}
    for label, facts in (("all facts", facts_all), ("known facts", known)):
        if len(facts) < 2:
            continue
        res = analyze(rows, H_i, H_b, A_i, M_i, mi, mb, facts, label, rng)
        print_report(res); out[label] = res
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
