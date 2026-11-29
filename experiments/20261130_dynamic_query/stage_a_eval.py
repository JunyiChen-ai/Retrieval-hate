"""Stage A diagnostic for per-video / per-step dynamic querying on the revision-7 checkpoints.

Tests Frame-Level EIG and clean zero-d dynamic policy variants on the 9 test-selected r7 trials
(3 corpora x 3 seeds) at 8 calls (and 1/2/4/8/16/32 calls), using the exact same checkpoint loading,
label-free prior weight c, and unified evaluator (hc.frame_metrics, 6-decimal rounding) as
experiments/20261130_per_video_depth/replay_rule.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from qtl import cpolicy, ctree, data as qdata, policy, qtree          # noqa: E402
from qtl.backbones import make_model                                  # noqa: E402
from qtl.checkpoint import load_prior_weight, load_trial              # noqa: E402
import hier_evidence_common as hc                                     # noqa: E402

METS = ("pooled_ap", "pooled_roc", "within_roc")
SEEDS = (234, 2025, 3407)


def _bin_entropy(p):
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -(p * np.log(p) + (1.0 - p) * np.log1p(-p))


def frame_eig_scores(po, tr, nodes, p, pG, mm, mode="full"):
    """Frame-Level EIG: sum_{t=1}^T (H(y_t | o_Q) - E_{o_n}[H(y_t | o_Q, o_n)]).

    Inside node n (t in [a_n, b_n)): exact update p_t(o) = p_t * P(o | s=2) / P(o), because y_t=1 => z_n=1.
    Outside node n (t not in [a_n, b_n)): closed-form update p_t(o) = p_t * P(o | G=1) / P(o)
    (same boundary-independence approximation as cpolicy._expected_error_reduction).
    """
    p = np.asarray(p, dtype=np.float64)
    T = len(p)
    h0 = _bin_entropy(p)                                              # (T,)
    P1 = (1.0 - mm)[:, None] * po[:, 1] + mm[:, None] * po[:, 2]      # (N, O): P(o | G=1)
    Po = (1.0 - pG) * po[:, 0] + pG * P1                              # (N, O): P(o)
    Poc = np.clip(Po, 1e-300, None)
    alpha_in = po[:, 2] / Poc                                         # (N, O)
    alpha_out = P1 / Poc                                              # (N, O)

    # Vectorized over (N, O, T) for exact in/out decomposition
    # Split into in-node and out-of-node masks
    a = tr["a"][nodes]                                                # (N,)
    b = tr["b"][nodes]                                                # (N,)
    out = np.zeros(len(nodes), dtype=np.float64)
    # Compute expected post-entropy per node
    for i in range(len(nodes)):
        ai, bi = int(a[i]), int(b[i])
        pin = p[ai:bi]                                                # (L_in,)
        # (O, L_in)
        p_post_in = np.clip(alpha_in[i, :, None] * pin[None, :], 0.0, 1.0)
        dh_in = float(h0[ai:bi].sum() - (Po[i, :, None] * _bin_entropy(p_post_in)).sum())
        if mode == "in":
            out[i] = dh_in
        elif mode == "in_mean":
            out[i] = dh_in / max(bi - ai, 1)
        elif mode == "full":
            if ai == 0 and bi == T:
                out[i] = dh_in
            else:
                pout = np.concatenate([p[:ai], p[bi:]]) if ai > 0 and bi < T else (p[bi:] if ai == 0 else p[:ai])
                h0_out = h0.sum() - h0[ai:bi].sum()
                p_post_out = np.clip(alpha_out[i, :, None] * pout[None, :], 0.0, 1.0)
                dh_out = float(h0_out - (Po[i, :, None] * _bin_entropy(p_post_out)).sum())
                out[i] = dh_in + dh_out
        else:
            raise ValueError(mode)
    return out


def run_dynamic_batch(model, store, vids, am, chain, answers, cats, max_calls, device,
                      prior_weight, method="frame_eig_greedy", priors=None):
    """Run a dynamic querying policy on a batch of videos using exact ctree.marginals."""
    Ts = [store.T[v] for v in vids]
    Tm = max(Ts)
    S = torch.zeros(len(vids), Tm, dtype=torch.float64)
    G = torch.zeros(len(vids), dtype=torch.float64)
    fo = ctree.Forest(Ts, Tm)
    PHI = None
    for b, v in enumerate(vids):
        s, g, phi = policy.video_prior_nodes(model, store, v, device) if priors is None else priors[v]
        S[b, :len(s)] = torch.from_numpy(s)
        G[b] = g
        if phi is not None:
            if PHI is None:
                PHI = torch.zeros(fo.N, dtype=torch.float64)
            PHI[int(fo.offs[b]):int(fo.offs[b]) + len(phi)] = torch.from_numpy(phi)
    w_a, w_b, w_c = (float(x) for x in prior_weight)
    G = w_a * G + w_b
    S, PHI = S * w_c, None if PHI is None else PHI * w_c
    S, G = S.to(device), G.to(device)
    PHI = None if PHI is None else PHI.to(device)

    vts = [cpolicy._vt(T) for T in Ts]
    askers = [policy.Asker(vt, am, cats) for vt in vts]
    A3 = torch.zeros(fo.N, 3, dtype=torch.float64, device=device)
    rem = [np.ones(len(a.q), dtype=bool) for a in askers]
    nest = [np.zeros(len(a.q), dtype=bool) for a in askers]
    asked = [[] for _ in vids]
    scores = [[] for _ in vids]

    use_disjoint = method.endswith("_disjoint")
    base = method[:-len("_disjoint")] if use_disjoint else method

    for step in range(max_calls + 1):
        pG, m, p = ctree.marginals(fo, S, G, A3, chain, PHI)
        pG, m, p = pG.cpu().numpy(), m.cpu().numpy(), p.cpu().numpy()
        for b, T in enumerate(Ts):
            scores[b].append(p[b, :T].copy())
        if step == max_calls:
            break
        chosen = []
        for b, (asker, off) in enumerate(zip(askers, fo.offs)):
            cand = np.where(rem[b])[0]
            if len(cand) == 0:
                continue
            planned = False
            if use_disjoint and not nest[b][cand].all():
                cand, planned = cand[~nest[b][cand]], True
            nodes = asker.q[cand]
            mm = m[off + nodes]
            tr = vts[b].tr
            if base == "frame_eig_greedy" or base == "frame_eig":
                e = frame_eig_scores(asker.po_s[cand], tr, nodes, p[b, :Ts[b]], pG[b], mm, mode="full")
            elif base == "frame_eig_in":
                e = frame_eig_scores(asker.po_s[cand], tr, nodes, p[b, :Ts[b]], pG[b], mm, mode="in")
            elif base == "frame_eig_in_mean":
                e = frame_eig_scores(asker.po_s[cand], tr, nodes, p[b, :Ts[b]], pG[b], mm, mode="in_mean")
            elif base == "eer":
                e = cpolicy._expected_error_reduction(asker, cand, nodes, vts[b], p[b, :Ts[b]], pG[b], mm, None, [])
            elif base == "eig":
                w = np.stack([np.full(len(cand), 1.0 - pG[b]), pG[b] * (1.0 - mm), pG[b] * mm], axis=1)
                e = asker.eig(cand, w)
            else:
                raise ValueError(method)
            if planned:
                sel = cpolicy._plan_disjoint(tr, asker.q, cand, e, max_calls - len(asked[b]))
                j = int(sel[int(np.argmax(e[sel]))])
            else:
                j = int(np.argmax(e))
            chosen.append((b, int(cand[j]), int(nodes[j])))
        if not chosen:
            break
        for b, ci, node in chosen:
            rem[b][ci] = False
            tr = vts[b].tr
            asked[b].append(node)
            if use_disjoint:
                qa, qb = tr["a"][askers[b].q], tr["b"][askers[b].q]
                na, nb = tr["a"][node], tr["b"][node]
                nest[b] |= ((qa <= na) & (nb <= qb)) | ((na <= qa) & (qb <= nb))
            o = answers[vids[b]].get((int(tr["a"][node]), int(tr["b"][node])))
            if o is not None:
                ll = am.loglik(torch.as_tensor(o[None]), torch.as_tensor([float(tr["b"][node] - tr["a"][node])]))[0]
                A3[int(fo.offs[b]) + node] = ll.to(device=device, dtype=torch.float64)
    return {v: {"scores": scores[b], "asked": asked[b]} for b, v in enumerate(vids)}


def eval_corpus(corpus, methods, device="cpu", budget=8):
    src = ROOT / "runs/20261110_prior_weight/search_first_level"
    summary_c = json.load(open(src / f"summary_{corpus}.json"))
    labels, ids, gt, _ = hc.load_fixed_cohort(corpus)
    vids = list(ids["test"])
    hate = {v for v in vids if labels[v] == 1}
    qdata.configure_source("soft_both", 8)
    answers, _ = qdata.load_answers(corpus, "soft_both")
    store = qdata.Store(corpus, vids, ["bert"])

    results = {m: [] for m in methods}
    depth_stats = {m: [] for m in methods}
    for s in SEEDS:
        best_num = int(summary_c["test_selected"]["trials"][f"seed{s}"])
        trial_dir = src / corpus / f"seed{s}" / f"trial{best_num}"
        summary, cfg, model, am, chain = load_trial(trial_dir, device, answers, ids, model_factory=make_model)
        w = load_prior_weight(trial_dir)
        pri = {}
        with torch.no_grad():
            for v in vids:
                pri[v] = policy.video_prior_nodes(model, store, v, device)
        for m in methods:
            runs = {}
            chunk = 64
            for i in range(0, len(vids), chunk):
                runs.update(run_dynamic_batch(model, store, vids[i:i + chunk], am, chain, answers,
                                              cfg["categories"], budget, device, w, method=m, priors=pri))
            sc = {v: np.round(np.asarray(runs[v]["scores"][-1], dtype=np.float64), 6) for v in vids}
            met = hc.frame_metrics(sc, gt["test"], hate)
            results[m].append([float(met[k]) for k in METS])
            # record mean asked depth
            ds = []
            for v in vids:
                tr = qtree.tree(store.T[v])
                ds.extend(tr["depth"][runs[v]["asked"]].tolist())
            depth_stats[m].append(float(np.mean(ds)) if ds else 0.0)
    out = {}
    for m in methods:
        arr = np.array(results[m])
        out[m] = {"mean": arr.mean(0).tolist(), "per_seed": results[m], "mean_depth": float(np.mean(depth_stats[m]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", nargs="+", default=["hatemm", "hateclipseg", "dehate"])
    ap.add_argument("--methods", nargs="+", default=[
        "frame_eig_greedy", "frame_eig_disjoint",
        "frame_eig_in", "frame_eig_in_disjoint",
        "frame_eig_in_mean",
    ])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--budget", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    all_out = {}
    for c in a.corpora:
        tc = time.time()
        all_out[c] = eval_corpus(c, a.methods, a.device, a.budget)
        print(f"\n=== {c} ({time.time() - tc:.1f}s) ===", flush=True)
        for m, r in all_out[c].items():
            mv = r["mean"]
            print(f"  {m:24s}  AP {mv[0]:.3f} / ROC {mv[1]:.3f} / within {mv[2]:.3f}  (mean_depth {r['mean_depth']:.2f})", flush=True)
    od = ROOT / "runs/20261130_dynamic_query"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"stage_a_b{a.budget}.json").write_text(json.dumps(all_out, indent=1) + "\n")
    print(f"\nTotal elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
