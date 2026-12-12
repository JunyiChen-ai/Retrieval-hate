"""Question policy and exact posterior under an answer model with a per-video response class (am3.py), many videos at
once. The loop, the wave plan, the answer reading and the likelihood-weight hook follow cpolicy.run_batch
(order="frame_eig_chain", plan="wave"); with a one-class model (am3.Single of the checkpoint's table) the results
equal cpolicy.run_batch (checked by replay.py --check).

Posterior. For every class k one exact tree inference with the answers' log-likelihood rows under that class; the
classes are combined with P(k, G | answers), as ctree.marginals_mix (all classes are run in one batched pass: the
batch of videos is repeated K times). Zero-inflated chain only (asserted): log W1_k = g + log V1_k(answers) -
log V1(no answers), log W0_k = sum of the state-0 rows.

Kind "ordf" (am3): a non-hateful video has its own chain of elevated seconds; log W0_k sums it out on the tree, and
the state-0 answer probabilities of the score are the video's predictive mixture of the rows 0 and e.

Question score (order "frame_eig_chain"): the HALT score with the class in the expectation. For a candidate node n and
an answer o, with post[k, G] = P(k, G | answers), r^k_t = P(y_t = 1 | G = 1, k, answers), m^k_n = P(z_n = 1 | G = 1, k,
answers), P1^k(o) = (1 - m^k_n) P(o | 1, k) + m^k_n P(o | 2, k):
    P(o) = sum_k post[k, 0] P(o | 0, k) + post[k, 1] P1^k(o)
    p_t(o) = sum_k post[k, 1] r^k_t P(o | 2, k) / P(o)   for t in n   (exact within a class: y_t = 1 implies z_n = 1)
    p_t(o) = sum_k post[k, 1] r^k_t P1^k(o) / P(o)       for t outside n (within a class only P(G) moves, as in HALT;
                                                          the class posterior moves every second of the video)
    score = N_eff(L) mean_{t in n} [h(p_t) - E_o h(p_t(o))] + N_eff(T - L) mean_{t outside n} [...],
N_eff(L) = 1 + (L - 1) r_switch. The answer of a node therefore also counts for what it says about the video's class,
i.e. for how every other answer of the video is to be read.
order "oneshot": the same score of every node before any call, kept fixed. order "first": the first candidate (fixed
question sets, e.g. the equal windows; the final posterior does not depend on the order).
"""
from __future__ import annotations

import types

import numpy as np
import torch

from common import cpolicy, ctree, policy, qtree

H = cpolicy._bin_entropy


class Inference:
    """Batched exact posterior for B videos and K classes."""

    def __init__(self, Ts, S, G, PHI, chain, K, logw, neg_chain=None):
        self.neg_chain = neg_chain
        assert getattr(chain, "zero_inflated", False), "mixpolicy implements the zero-inflated chain"
        self.B, self.K, self.Tm = len(Ts), int(K), int(S.shape[1])
        self.fo = ctree.Forest(Ts, self.Tm)
        self.N = self.fo.N
        self.foK = self.fo if K == 1 else ctree.Forest(list(Ts) * K, self.Tm)
        self.S, self.G = S.repeat(K, 1), G.repeat(K)
        self.PHI = None if PHI is None else PHI.repeat(K)
        self.chain_d = ctree._DoubleChain(chain)
        self.logw = torch.as_tensor(np.asarray(logw), dtype=torch.float64)[:, None]
        with torch.no_grad():
            self.v1_prior, _, _ = ctree._up(self.foK, self.S, torch.zeros(K * self.N, 3, dtype=torch.float64),
                                            self.chain_d, None, self.PHI)

    def __call__(self, A3K, A0K=None):
        """A3K (K, N, 3) -> pG (B,), p (B, Tm), post (K, B, 2), mk (K, N), R (K, B, Tm) = P(y_t | G = 1, k, o), m0.
        With a chain for the non-hateful videos (am3 kind "ordf"): A0K (K, N, 3) = rows (0, 0, e) of the answered
        nodes; log W0_k = log sum over the elevated runs; m0 (K, N) = P(node has an elevated second | G = 0, k, o)."""
        K, B, N = self.K, self.B, self.N
        m0, lw0 = None, None
        if self.neg_chain is not None:
            with torch.enable_grad():
                e0 = torch.zeros(K * N, dtype=torch.float64, requires_grad=True)
                v1n, w0n, lp0n = ctree._up(self.foK, torch.zeros_like(self.S), A0K.reshape(K * N, 3), self.neg_chain,
                                           e0)
                tot = torch.logaddexp(v1n, w0n + lp0n)
                m0 = torch.autograd.grad(tot.sum(), e0)[0].view(K, N).numpy()
            lw0 = tot.detach()
        with torch.enable_grad():
            s = self.S.clone().requires_grad_(True)
            eta = torch.zeros(K * N, dtype=torch.float64, requires_grad=True)
            v1, _, lp0 = ctree._up(self.foK, s, A3K.reshape(K * N, 3), self.chain_d, eta, self.PHI)
            gs, ge = torch.autograd.grad(v1.sum(), (s, eta))
        w1 = (self.G + v1.detach() - self.v1_prior).view(K, B) + self.logw
        w0 = (lp0.detach() if lw0 is None else lw0).view(K, B) + self.logw
        Z = torch.logsumexp(torch.cat([w1, w0]), dim=0)
        P1, P0 = torch.exp(w1 - Z), torch.exp(w0 - Z)
        R = gs.view(K, B, self.Tm)
        return (P1.sum(0).numpy(), (P1[:, :, None] * R).sum(0).numpy(), torch.stack([P0, P1], -1).numpy(),
                ge.view(K, N).numpy(), R.numpy(), m0)


def frame_eig_mix(po, tr, nodes, R, post, mk, switch_rate):
    """Module docstring. po (K, n, 3, O) P(o | s, k) of the candidates, R (K, T), post (K, 2), mk (K, n)."""
    T = R.shape[1]
    n = len(nodes)
    mk = np.clip(mk, 0.0, 1.0)
    P1 = (1.0 - mk)[:, :, None] * po[:, :, 1] + mk[:, :, None] * po[:, :, 2]            # K, n, O
    Po = (post[:, 0][:, None, None] * po[:, :, 0] + post[:, 1][:, None, None] * P1).sum(0)   # n, O
    Poc = np.clip(Po, 1e-300, None)
    c_in = post[:, 1][:, None, None] * po[:, :, 2] / Poc[None]                          # K, n, O
    c_out = post[:, 1][:, None, None] * P1 / Poc[None]
    p = post[:, 1] @ R                                                                 # T
    h0 = H(p)
    a, b_ = tr["a"][nodes].astype(np.int64), tr["b"][nodes].astype(np.int64)
    L = np.maximum(b_ - a, 1).astype(np.float64)
    L_out = np.maximum(T - (b_ - a), 1).astype(np.float64)
    dh_in, dh_out = np.empty(n), np.empty(n)
    for st in range(0, n, 64):
        ed = min(st + 64, n)
        rows = np.arange(ed - st)
        ai, bi = a[st:ed], b_[st:ed]
        pin = np.einsum("kno,kt->not", c_in[:, st:ed], R)
        hin = h0[None] - (Po[st:ed, :, None] * H(np.clip(pin, 0.0, 1.0))).sum(1)
        cin = np.concatenate([np.zeros((ed - st, 1)), np.cumsum(hin, axis=1)], axis=1)
        dh_in[st:ed] = cin[rows, bi] - cin[rows, ai]
        pout = np.einsum("kno,kt->not", c_out[:, st:ed], R)
        hout = h0[None] - (Po[st:ed, :, None] * H(np.clip(pout, 0.0, 1.0))).sum(1)
        cout = np.concatenate([np.zeros((ed - st, 1)), np.cumsum(hout, axis=1)], axis=1)
        dh_out[st:ed] = cout[:, -1] - (cout[rows, bi] - cout[rows, ai])
    not_root = ~((a == 0) & (b_ == T))
    val = (dh_in / L) * (1.0 + (L - 1.0) * switch_rate)
    return val + np.where(not_root, (dh_out / L_out) * (1.0 + (L_out - 1.0) * switch_rate), 0.0)


def run_batch(store, vids, am, chain, answers, max_calls, priors, prior_weight=None, order="frame_eig_chain",
              plan="wave", allowed=None, ll_weight=None, hook=None, score_fn=None):
    """am: am3.AM3 or am3.Single (tables(length) -> (K, n, 3, O) log P(o | s, k); logw (K,)). priors: {video: (s, g,
    phi)}. prior_weight: the checkpoint's (a, b, c). allowed: per video the node ids that may be asked. ll_weight:
    cpolicy's hook, f(a, b, wave, T) -> weights of the video's answered nodes (rows of every class are multiplied).
    hook: diagnostic callback per (video, step) with the state namespace (probe.py); score_fn: replaces
    frame_eig_mix (same arguments) for diagnostic scores.
    Returns per video: scores (after 0..n calls), p_G, asked, eig, pk (class posterior after each number of calls)."""
    assert order in ("frame_eig_chain", "oneshot", "first") and plan in (None, "wave")
    r_sw = cpolicy._chain_switch_rate(chain)
    score = frame_eig_mix if score_fn is None else score_fn
    Ts = [store.T[v] for v in vids]
    Tm = max(Ts)
    B, K = len(vids), am.K
    S = torch.zeros(B, Tm, dtype=torch.float64)
    G = torch.zeros(B, dtype=torch.float64)
    PHI = None
    fo = ctree.Forest(Ts, Tm)
    for b, v in enumerate(vids):
        s, g, phi = priors[v]
        S[b, :len(s)] = torch.from_numpy(np.asarray(s, dtype=np.float64))
        G[b] = g
        if phi is not None:
            if PHI is None:
                PHI = torch.zeros(fo.N, dtype=torch.float64)
            PHI[int(fo.offs[b]):int(fo.offs[b]) + len(phi)] = torch.from_numpy(np.asarray(phi, dtype=np.float64))
    if prior_weight is not None:
        w_a, w_b, w_c = (float(x) for x in prior_weight)
        G = w_a * G + w_b
        S, PHI = S * w_c, None if PHI is None else PHI * w_c
    neg = getattr(am, "neg_chain", None)
    inf = Inference(Ts, S, G, PHI, chain, K, am.logw, neg)
    offs = inf.fo.offs
    vts = [cpolicy._vt(T) for T in Ts]
    tabs = [am.tables(vt.length[vt.q_ids]) for vt in vts]                # per video (K, nq, 3, O) log
    pos = [np.exp(t) for t in tabs]
    qpos = [{int(n): i for i, n in enumerate(vt.q_ids)} for vt in vts]
    A3K = torch.zeros(K, inf.N, 3, dtype=torch.float64)
    A0K = None if neg is None else torch.zeros(K, inf.N, 3, dtype=torch.float64)

    def eff(b, cand, off, m0):
        """(K, n, 3, O) probabilities of the candidates with the state-0 row a non-hateful video predicts."""
        po = pos[b][:, cand]
        if neg is None:
            return po
        q = np.clip(m0[:, off + vts[b].q_ids[cand]], 0.0, 1.0)[:, :, None]
        return np.stack([(1.0 - q) * po[:, :, 0] + q * po[:, :, 1], po[:, :, 2], po[:, :, 3]], axis=2)
    out = [{"scores": [], "p_G": [], "asked": [], "eig": [], "pk": []} for _ in vids]
    rem = [np.ones(len(vt.q_ids), dtype=bool) if allowed is None else
           np.isin(vt.q_ids, np.asarray(sorted(allowed[b]), dtype=np.int64)) for b, vt in enumerate(vts)]
    nest = [np.zeros(len(vt.q_ids), dtype=bool) for vt in vts]
    wave_id = [0] * B
    raw_ll = [[] for _ in vids]
    n_asked = [0] * B
    cache = {}
    for step in range(max_calls + 1):
        pG, p, post, mk, R, m0 = inf(A3K, A0K)
        for b, T in enumerate(Ts):
            if step <= len(vts[b].q_ids):
                out[b]["scores"].append(p[b, :T].copy())
                out[b]["p_G"].append(float(pG[b]))
                out[b]["pk"].append(post[:, b, :].sum(1).copy())
        if step == max_calls:
            break
        chosen = []
        for b, vt in enumerate(vts):
            cand = np.where(rem[b])[0]
            if len(cand) == 0:
                continue
            if plan == "wave":
                if nest[b][cand].all():
                    nest[b][:] = False
                    wave_id[b] += 1
                if not nest[b][cand].all():
                    cand = cand[~nest[b][cand]]
            nodes = vt.q_ids[cand]
            off = int(offs[b])
            if order == "first":
                e, j = np.zeros(len(cand)), 0
            elif order == "oneshot":
                if b not in cache:
                    assert step == 0
                    cache[b] = score(eff(b, np.arange(len(vt.q_ids)), off, m0), vt.tr, vt.q_ids, R[:, b, :Ts[b]],
                                     post[:, b, :], mk[:, off + vt.q_ids], r_sw)
                e = cache[b][cand]
                j = int(np.argmax(e))
            else:
                e = score(eff(b, cand, off, m0), vt.tr, nodes, R[:, b, :Ts[b]], post[:, b, :], mk[:, off + nodes],
                          r_sw)
                j = int(np.argmax(e))
            if hook is not None:
                hook(types.SimpleNamespace(b=b, vid=vids[b], step=step, T=Ts[b], vt=vt, cand=cand, nodes=nodes, e=e,
                                           j=j, off=off, inf=inf, A3K=A3K, p=p[b, :Ts[b]], pG=float(pG[b]),
                                           tabs=tabs[b], qpos=qpos[b], post=post[:, b, :]))
            chosen.append((b, int(cand[j]), int(nodes[j]), float(e[j])))
        if not chosen:
            break
        for b, cpos, node, e in chosen:
            rem[b][cpos] = False
            tr = vts[b].tr
            if plan == "wave":
                qa, qb = tr["a"][vts[b].q_ids], tr["b"][vts[b].q_ids]
                a_, b_ = tr["a"][node], tr["b"][node]
                nest[b] |= ((a_ <= qa) & (qb <= b_)) | ((qa <= a_) & (b_ <= qb))
            o = answers[vids[b]].get((int(tr["a"][node]), int(tr["b"][node])))
            if o is not None:
                ll = tabs[b][:, qpos[b][node], :, int(np.asarray(o)[0])]          # K, S
                if ll_weight is not None:
                    raw_ll[b].append((node, int(tr["a"][node]), int(tr["b"][node]), wave_id[b], ll))
                    wts = np.asarray(ll_weight(np.array([r[1] for r in raw_ll[b]]), np.array([r[2] for r in raw_ll[b]]),
                                               np.array([r[3] for r in raw_ll[b]]), Ts[b]), dtype=np.float64)
                    rows = np.stack([r[4] for r in raw_ll[b]], axis=1) * wts[None, :, None]   # K, n, S
                    idx = torch.as_tensor(np.array([r[0] for r in raw_ll[b]]) + int(offs[b]))
                    A3K[:, idx] = torch.as_tensor(rows[:, :, -3:])
                    if neg is not None:
                        A0K[:, idx] = torch.as_tensor(rows[:, :, [0, 0, 1]])
                else:
                    A3K[:, int(offs[b]) + node] = torch.as_tensor(ll[:, -3:])
                    if neg is not None:
                        A0K[:, int(offs[b]) + node] = torch.as_tensor(ll[:, [0, 0, 1]])
            out[b]["asked"].append(node)
            out[b]["eig"].append(e)
            n_asked[b] += 1
    return {v: r for v, r in zip(vids, out)}


def kish(x=0.5):
    """m1's weight rule kish:x: weight 1 / (1 + (m_n - 1) x), m_n = mean over the node's seconds of the number of
    asked nodes covering the second (copy of m1/stage_a.py make_weight)."""
    def cover(a, b, T):
        c = np.zeros(T + 1)
        np.add.at(c, a, 1.0)
        np.add.at(c, b, -1.0)
        return np.cumsum(c)[:T]

    def mean_over(v, a, b):
        cs = np.concatenate([[0.0], np.cumsum(v)])
        return (cs[b] - cs[a]) / np.maximum(b - a, 1)
    return lambda a, b, w, T: 1.0 / (1.0 + (mean_over(cover(a, b, T), a, b) - 1.0) * x)
