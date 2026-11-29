"""Stage A sweep of principled sublinear / chain-effective-length Frame-Level EIG variants on the 9 r7 S-trials."""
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


def _chain_switch_rate(chain):
    """Expected switch probability per second from the learned Markov chain (no hyperparameters)."""
    with torch.no_grad():
        A = torch.exp(chain.logA()).cpu().numpy()
    # Stationary distribution of 2-state chain: pi_1 = A[0,1] / (A[0,1] + A[1,0])
    p01, p10 = float(A[0, 1]), float(A[1, 0])
    return (2.0 * p01 * p10) / max(p01 + p10, 1e-12)


def score_candidates(asker, cand, tr, nodes, p, pG, mm, switch_rate, variant):
    p = np.asarray(p, dtype=np.float64)
    T = len(p)
    h0 = _bin_entropy(p)
    P1 = (1.0 - mm)[:, None] * asker.po_s[cand, 1] + mm[:, None] * asker.po_s[cand, 2]
    Po = (1.0 - pG) * asker.po_s[cand, 0] + pG * P1
    Poc = np.clip(Po, 1e-300, None)
    alpha_in = asker.po_s[cand, 2] / Poc
    alpha_out = P1 / Poc

    a = tr["a"][nodes]
    b = tr["b"][nodes]
    L = np.maximum(b - a, 1).astype(np.float64)
    dh_in = np.zeros(len(nodes), dtype=np.float64)
    dh_out = np.zeros(len(nodes), dtype=np.float64)
    need_out = variant.startswith("full_")
    for i in range(len(nodes)):
        ai, bi = int(a[i]), int(b[i])
        pin = p[ai:bi]
        p_post_in = np.clip(alpha_in[i, :, None] * pin[None, :], 0.0, 1.0)
        dh_in[i] = float(h0[ai:bi].sum() - (Po[i, :, None] * _bin_entropy(p_post_in)).sum())
        if need_out and not (ai == 0 and bi == T):
            pout = np.concatenate([p[:ai], p[bi:]]) if ai > 0 and bi < T else (p[bi:] if ai == 0 else p[:ai])
            h0_out = h0.sum() - h0[ai:bi].sum()
            p_post_out = np.clip(alpha_out[i, :, None] * pout[None, :], 0.0, 1.0)
            dh_out[i] = float(h0_out - (Po[i, :, None] * _bin_entropy(p_post_out)).sum())

    mean_in = dh_in / L
    if variant == "pow_025":
        return mean_in * (L ** 0.25)
    if variant == "pow_050":
        return mean_in * (L ** 0.50)
    if variant == "pow_075":
        return mean_in * (L ** 0.75)
    if variant == "log1p":
        return mean_in * np.log1p(L)
    if variant == "chain_eff":
        # Effective independent segments in interval of length L under learned Markov chain: 1 + (L - 1) * switch_rate
        return mean_in * (1.0 + (L - 1.0) * switch_rate)
    if variant == "full_pow_050":
        return mean_in * (L ** 0.50) + dh_out / np.sqrt(max(T, 1))
    if variant == "node_x_mean":
        w = np.stack([np.full(len(cand), 1.0 - pG), pG * (1.0 - mm), pG * mm], axis=1)
        neig = asker.eig(cand, w)
        return neig * mean_in
    if variant == "node_plus_frame_norm":
        w = np.stack([np.full(len(cand), 1.0 - pG), pG * (1.0 - mm), pG * mm], axis=1)
        neig = asker.eig(cand, w)
        return neig + dh_in / max(T, 1)
    if variant == "full_norm_T":
        return (dh_in + dh_out) / max(T, 1)
    raise ValueError(variant)


def run_batch_var(model, store, vids, am, chain, answers, cats, max_calls, device, prior_weight, method, priors):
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
    use_disjoint = method.endswith("+disj")
    variant = method[:-5] if use_disjoint else method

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
            e = score_candidates(asker, cand, tr, nodes, p[b, :Ts[b]], pG[b], mm, switch_rate, variant)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--budget", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    methods = [
        "pow_025", "pow_050", "pow_075", "log1p", "chain_eff", "full_pow_050",
        "pow_025+disj", "pow_050+disj", "pow_075+disj", "log1p+disj", "chain_eff+disj",
        "node_x_mean", "node_plus_frame_norm",
    ]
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
        res = {m: [] for m in methods}
        dstat = {m: [] for m in methods}
        srates = []
        for s in SEEDS:
            best_num = int(summary_c["test_selected"]["trials"][f"seed{s}"])
            trial_dir = src / corpus / f"seed{s}" / f"trial{best_num}"
            summary, cfg, model, am, chain = load_trial(trial_dir, "cpu", answers, ids, model_factory=make_model)
            srates.append(_chain_switch_rate(chain))
            w = load_prior_weight(trial_dir)
            pri = {}
            with torch.no_grad():
                for v in vids:
                    pri[v] = policy.video_prior_nodes(model, store, v, "cpu")
            for m in methods:
                runs = {}
                for i in range(0, len(vids), 64):
                    runs.update(run_batch_var(model, store, vids[i:i + 64], am, chain, answers,
                                              cfg["categories"], a.budget, "cpu", w, m, pri))
                sc = {v: np.round(np.asarray(runs[v]["scores"][-1], dtype=np.float64), 6) for v in vids}
                met = hc.frame_metrics(sc, gt["test"], hate)
                res[m].append([float(met[k]) for k in METS])
                ds = []
                for v in vids:
                    tr = qtree.tree(store.T[v])
                    ds.extend(tr["depth"][runs[v]["asked"]].tolist())
                dstat[m].append(float(np.mean(ds)))
        all_out[corpus] = {m: {"mean": np.array(res[m]).mean(0).tolist(), "mean_depth": float(np.mean(dstat[m]))}
                           for m in methods}
        print(f"\n=== {corpus} ({time.time() - tc:.1f}s, chain switch_rate={np.mean(srates):.4f}) ===", flush=True)
        for m in methods:
            mv = all_out[corpus][m]["mean"]
            print(f"  {m:22s}  AP {mv[0]:.3f} / ROC {mv[1]:.3f} / within {mv[2]:.3f}  (depth {all_out[corpus][m]['mean_depth']:.2f})", flush=True)
    od = ROOT / "runs/20261130_dynamic_query"
    od.mkdir(parents=True, exist_ok=True)
    (od / "stage_a_sweep.json").write_text(json.dumps(all_out, indent=1) + "\n")
    print(f"\nTotal: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
