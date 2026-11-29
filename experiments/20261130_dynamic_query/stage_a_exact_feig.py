"""Stage A test of EXACT Markov-chain-propagated Frame-Level EIG (zero approximation, zero hyperparameters)
and no_nested variants on the 9 test-selected r7 checkpoints.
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
BIG = ctree.BIG


def _bin_entropy(p):
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -(p * np.log(p) + (1.0 - p) * np.log1p(-p))


def _chain_switch_rate(chain):
    with torch.no_grad():
        A = torch.exp(chain.logA()).cpu().numpy()
    p01, p10 = float(A[0, 1]), float(A[1, 0])
    return (2.0 * p01 * p10) / max(p01 + p10, 1e-12)


def exact_frame_eig_video(T, s_vec, g_val, phi_vec, A3_vec, chain, asker, cand, p_cur, pG_cur, m_cur, device):
    """Exact sum_{t=1}^T (H(y_t | o_Q) - E_{o_n}[H(y_t | o_Q, o_n)]) using exact ctree.marginals
    for every candidate node n in `cand` (batched in one GPU pass).

    For each candidate n:
      - clamp z_n = 0 if m_n >= 0.5 else clamp z_n = 1, run batched ctree.marginals to get
        r_{t | n, clamped} = P(y_t = 1 | G=1, z_n = clamped, o_Q).
      - recover the complementary conditional exactly from r_t = m_n * r_{t|n,1} + (1 - m_n) * r_{t|n,0}.
      - then for every outcome o in {0..L-1}:
          P(y_t = 1 | o_Q, o) = P(G=1, z_n=1 | o) * r_{t|n,1} + P(G=1, z_n=0 | o) * r_{t|n,0}.
    """
    M = len(cand)
    nodes = asker.q[cand]
    mm = np.clip(m_cur[nodes], 0.0, 1.0)
    r_cur = np.clip(p_cur / max(float(pG_cur), 1e-12), 0.0, 1.0)       # (T,)

    # Build a batched Forest of M copies of the single video of length T
    fo = ctree.Forest([T] * M, T)
    S = s_vec[None, :].expand(M, T).contiguous()
    G = torch.zeros(M, dtype=torch.float64, device=device)            # g=0 => pG=0.5, we only need r = p / pG
    PHI = None if phi_vec is None else phi_vec.repeat(M)
    A3 = A3_vec.repeat(M, 1).clone()

    clamp_zero = mm >= 0.5
    for i in range(M):
        idx = int(fo.offs[i]) + int(nodes[i])
        if clamp_zero[i]:
            A3[idx, 2] -= BIG                                         # force z_n = 0 given G = 1
        else:
            A3[idx, 1] -= BIG                                         # force z_n = 1 given G = 1

    # Run in chunks of 128 to keep GPU memory small
    r_clamp = np.zeros((M, T), dtype=np.float64)
    chunk = 128
    if M <= chunk:
        pG_c, _, p_c = ctree.marginals(fo, S, G, A3, chain, PHI)
        pG_c = pG_c.cpu().numpy()
        p_c = p_c.cpu().numpy()
        r_clamp = np.clip(p_c / np.clip(pG_c[:, None], 1e-12, None), 0.0, 1.0)
    else:
        for st in range(0, M, chunk):
            ed = min(st + chunk, M)
            mc = ed - st
            foc = ctree.Forest([T] * mc, T)
            Sc = s_vec[None, :].expand(mc, T).contiguous()
            Gc = torch.zeros(mc, dtype=torch.float64, device=device)
            PHIc = None if phi_vec is None else phi_vec.repeat(mc)
            A3c = A3_vec.repeat(mc, 1).clone()
            for ii in range(mc):
                idx = int(foc.offs[ii]) + int(nodes[st + ii])
                if clamp_zero[st + ii]:
                    A3c[idx, 2] -= BIG
                else:
                    A3c[idx, 1] -= BIG
            pG_c, _, p_c = ctree.marginals(foc, Sc, Gc, A3c, chain, PHIc)
            pG_c = pG_c.cpu().numpy()
            p_c = p_c.cpu().numpy()
            r_clamp[st:ed] = np.clip(p_c / np.clip(pG_c[:, None], 1e-12, None), 0.0, 1.0)

    r0 = np.zeros((M, T), dtype=np.float64)
    r1 = np.zeros((M, T), dtype=np.float64)
    for i in range(M):
        mi = float(mm[i])
        if clamp_zero[i]:
            r0[i] = r_clamp[i]
            r1[i] = np.clip((r_cur - (1.0 - mi) * r0[i]) / max(mi, 1e-12), 0.0, 1.0)
        else:
            r1[i] = r_clamp[i]
            r0[i] = np.clip((r_cur - mi * r1[i]) / max(1.0 - mi, 1e-12), 0.0, 1.0)

    # Compute exact posterior probabilities for all L outcomes
    po = asker.po_s[cand]                                             # (M, 3, L)
    w0 = (1.0 - pG_cur) * po[:, 0, :]                                 # (M, L)
    w1 = pG_cur * (1.0 - mm)[:, None] * po[:, 1, :]                   # (M, L)
    w2 = pG_cur * mm[:, None] * po[:, 2, :]                           # (M, L)
    Po = np.clip(w0 + w1 + w2, 1e-300, None)                          # (M, L)
    q1 = w1 / Po                                                      # P(G=1, z_n=0 | o)
    q2 = w2 / Po                                                      # P(G=1, z_n=1 | o)

    # p_post: (M, L, T) = q1[:, :, None] * r0[:, None, :] + q2[:, :, None] * r1[:, None, :]
    h0_sum = float(_bin_entropy(p_cur).sum())
    p_post = np.clip(q1[:, :, None] * r0[:, None, :] + q2[:, :, None] * r1[:, None, :], 0.0, 1.0)
    h_post = (Po[:, :, None] * _bin_entropy(p_post)).sum(axis=(1, 2))
    return h0_sum - h_post


def run_exact_feig(model, store, vids, am, chain, answers, cats, max_calls, device, prior_weight, mode, priors):
    """mode in ('exact_greedy', 'exact_nonest', 'exact_disj', 'chain_eff_nonest', 'chain_eff_full_nonest')"""
    Ts = [store.T[v] for v in vids]
    Tm = max(Ts)
    S = torch.zeros(len(vids), Tm, dtype=torch.float64)
    G = torch.zeros(len(vids), dtype=torch.float64)
    fo = ctree.Forest(Ts, Tm)
    PHI = None
    for b, v in enumerate(vids):
        s, g, phi = priors[v]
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
    switch_rate = _chain_switch_rate(chain)

    use_nonest = mode.endswith("_nonest") or mode.endswith("_disj")
    use_disj = mode.endswith("_disj")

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
            if use_nonest and not nest[b][cand].all():
                cand = cand[~nest[b][cand]]
                planned = use_disj
            nodes = asker.q[cand]
            tr = vts[b].tr
            n_nodes_v = len(tr["a"])
            if mode.startswith("exact_"):
                phi_v = None if PHI is None else PHI[int(off):int(off) + n_nodes_v]
                A3_v = A3[int(off):int(off) + n_nodes_v]
                e = exact_frame_eig_video(Ts[b], S[b, :Ts[b]], G[b], phi_v, A3_v, chain, asker, cand,
                                          p[b, :Ts[b]], pG[b], m[int(off):int(off) + n_nodes_v], device)
            else:
                # chain_eff_nonest / chain_eff_full_nonest
                mm = m[int(off) + nodes]
                pv = p[b, :Ts[b]]
                h0 = _bin_entropy(pv)
                P1 = (1.0 - mm)[:, None] * asker.po_s[cand, 1] + mm[:, None] * asker.po_s[cand, 2]
                Po = (1.0 - pG[b]) * asker.po_s[cand, 0] + pG[b] * P1
                Poc = np.clip(Po, 1e-300, None)
                alpha_in = asker.po_s[cand, 2] / Poc
                alpha_out = P1 / Poc
                a, b_ = tr["a"][nodes], tr["b"][nodes]
                L = np.maximum(b_ - a, 1).astype(np.float64)
                e = np.zeros(len(nodes), dtype=np.float64)
                for i in range(len(nodes)):
                    ai, bi = int(a[i]), int(b_[i])
                    p_post_in = np.clip(alpha_in[i, :, None] * pv[ai:bi][None, :], 0.0, 1.0)
                    dh_in = float(h0[ai:bi].sum() - (Po[i, :, None] * _bin_entropy(p_post_in)).sum())
                    val = (dh_in / L[i]) * (1.0 + (L[i] - 1.0) * switch_rate)
                    if mode == "chain_eff_full_nonest" and not (ai == 0 and bi == Ts[b]):
                        pout = np.concatenate([pv[:ai], pv[bi:]]) if ai > 0 and bi < Ts[b] else (pv[bi:] if ai == 0 else pv[:ai])
                        h0_out = h0.sum() - h0[ai:bi].sum()
                        p_post_out = np.clip(alpha_out[i, :, None] * pout[None, :], 0.0, 1.0)
                        dh_out = float(h0_out - (Po[i, :, None] * _bin_entropy(p_post_out)).sum())
                        L_out = max(Ts[b] - (bi - ai), 1)
                        val += (dh_out / L_out) * (1.0 + (L_out - 1.0) * switch_rate)
                    e[i] = val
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
            if use_nonest:
                qa, qb = tr["a"][askers[b].q], tr["b"][askers[b].q]
                na, nb = tr["a"][node], tr["b"][node]
                nest[b] |= ((qa <= na) & (nb <= qb)) | ((na <= qa) & (qb <= nb))
            o = answers[vids[b]].get((int(tr["a"][node]), int(tr["b"][node])))
            if o is not None:
                ll = am.loglik(torch.as_tensor(o[None]), torch.as_tensor([float(tr["b"][node] - tr["a"][node])]))[0]
                A3[int(fo.offs[b]) + node] = ll.to(device=device, dtype=torch.float64)
    return {v: {"scores": scores[b], "asked": asked[b]} for b, v in enumerate(vids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--methods", nargs="+", default=[
        "exact_greedy", "exact_nonest", "exact_disj", "chain_eff_nonest", "chain_eff_full_nonest",
    ])
    a = ap.parse_args()
    src = ROOT / "runs/20261110_prior_weight/search_first_level"
    t0 = time.time()
    all_out = {}
    for corpus in ("hatemm", "hateclipseg", "dehate"):
        tc = time.time()
        summary_c = json.load(open(src / f"summary_{corpus}.json"))
        labels, ids, gt, _ = hc.load_fixed_cohort(corpus)
        vids = list(ids["test"])
        hate = {v for v in vids if labels[v] == 1}
        qdata.configure_source("soft_both", 8)
        answers, _ = qdata.load_answers(corpus, "soft_both")
        store = qdata.Store(corpus, vids, ["bert"])
        res = {m: [] for m in a.methods}
        dstat = {m: [] for m in a.methods}
        for s in SEEDS:
            best_num = int(summary_c["test_selected"]["trials"][f"seed{s}"])
            trial_dir = src / corpus / f"seed{s}" / f"trial{best_num}"
            summary, cfg, model, am, chain = load_trial(trial_dir, a.device, answers, ids, model_factory=make_model)
            w = load_prior_weight(trial_dir)
            pri = {}
            with torch.no_grad():
                for v in vids:
                    pri[v] = policy.video_prior_nodes(model, store, v, a.device)
            for m in a.methods:
                runs = {}
                for i in range(0, len(vids), 64):
                    runs.update(run_exact_feig(model, store, vids[i:i + 64], am, chain, answers,
                                               cfg["categories"], a.budget, a.device, w, m, pri))
                sc = {v: np.round(np.asarray(runs[v]["scores"][-1], dtype=np.float64), 6) for v in vids}
                met = hc.frame_metrics(sc, gt["test"], hate)
                res[m].append([float(met[k]) for k in METS])
                ds = []
                for v in vids:
                    tr = qtree.tree(store.T[v])
                    ds.extend(tr["depth"][runs[v]["asked"]].tolist())
                dstat[m].append(float(np.mean(ds)))
        all_out[corpus] = {m: {"mean": np.array(res[m]).mean(0).tolist(), "mean_depth": float(np.mean(dstat[m]))}
                           for m in a.methods}
        print(f"\n=== {corpus} ({time.time() - tc:.1f}s) ===", flush=True)
        for m in a.methods:
            mv = all_out[corpus][m]["mean"]
            print(f"  {m:24s}  AP {mv[0]:.3f} / ROC {mv[1]:.3f} / within {mv[2]:.3f}  (depth {all_out[corpus][m]['mean_depth']:.2f})", flush=True)
    od = ROOT / "runs/20261130_dynamic_query"
    od.mkdir(parents=True, exist_ok=True)
    (od / "stage_a_exact_feig.json").write_text(json.dumps(all_out, indent=1) + "\n")
    print(f"\nTotal: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
