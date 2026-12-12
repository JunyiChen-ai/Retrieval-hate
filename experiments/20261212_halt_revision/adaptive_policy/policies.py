"""Policies of the adaptive-policy study (README.md). Every policy is a set of arguments of cpolicy.run_batch (the
official exact tree inference, answer reading and masking); a policy changes only which node is asked next (callable
`order`, `allowed`, `first`, `cover`, `budgets`) or, where stated, the likelihood weights (`ll_weight`).

REG[name] = (anytime, uses_labels, make). make(ctx, K) -> dict(kw=..., per_video=..., max_calls=..., eval_B=...).
anytime: the first K' < K questions do not depend on K, so one run with 16 calls gives K = 4, 8, 16.
uses_labels: diagnosis only (oracles, probes); never a candidate method."""
from __future__ import annotations

import types

import numpy as np
from scipy.stats import rankdata, spearmanr
import torch

import ap_common as A
from ap_common import C, RC, cpolicy, ctree, qtree

REG = {}
MAX_NODES = 250000
_FORESTS = {}
H = cpolicy._bin_entropy


def reg(name, anytime=True, labels=False):
    def deco(f):
        REG[name] = (anytime, labels, f)
        return f
    return deco


class Ctx:
    """One checkpoint on one corpus split: cp (C.Corpus), loaded (C.Corpus.load), seed, r (chain switch rate),
    rec (free list for recording policies)."""

    def __init__(self, cp, loaded, seed, trial):
        self.cp, self.loaded, self.seed, self.trial = cp, loaded, seed, trial
        self.r = cpolicy._chain_switch_rate(loaded[3])
        self.rec = []


def _ent(P):
    return -(P * np.log(np.clip(P, 1e-300, None))).sum(-1)


def terms(x, r=None):
    """Decomposed utilities of the candidates x.cand under the current posterior (same closed forms as
    cpolicy._frame_eig_chain: exact inside the node; outside the node only P(G = 1) moves).
    in_sum / out_sum: sum over the seconds inside / outside the node of the expected reduction of the binary entropy of
    p_t = P(y_t = 1 | answers). loc_sum: the same inside the node for r_t = P(y_t = 1 | G = 1, answers), answers drawn
    from P(o | G = 1) (localisation given the video is hateful; no video-state part). I_G = I(o; G), I_z = I(o; z_n |
    G = 1) in nats. L, L_out: seconds inside / outside. halt: HALT's score when r (switch rate) is given."""
    po = x.asker.po_s[x.cand]
    tr, nodes = x.vt.tr, x.nodes
    p = np.asarray(x.p, dtype=np.float64)
    pG, mm = float(x.pG), x.mm
    T, N = len(p), len(nodes)
    P1 = (1.0 - mm)[:, None] * po[:, 1] + mm[:, None] * po[:, 2]
    Po = (1.0 - pG) * po[:, 0] + pG * P1
    Poc, P1c = np.clip(Po, 1e-300, None), np.clip(P1, 1e-300, None)
    a_in, a_out, a_loc = po[:, 2] / Poc, P1 / Poc, po[:, 2] / P1c
    a, b = tr["a"][nodes].astype(np.int64), tr["b"][nodes].astype(np.int64)
    L = np.maximum(b - a, 1).astype(np.float64)
    L_out = np.maximum(T - (b - a), 1).astype(np.float64)
    rr = np.clip(p / max(pG, 1e-12), 0.0, 1.0)
    h0, hr = H(p), H(rr)
    out = {k: np.empty(N) for k in ("in_sum", "out_sum", "loc_sum")}
    for st in range(0, N, 64):
        ed = min(st + 64, N)
        rows = np.arange(ed - st)
        ai, bi = a[st:ed], b[st:ed]

        def seg(mat, inside):
            c = np.concatenate([np.zeros((ed - st, 1)), np.cumsum(mat, axis=1)], axis=1)
            s_in = c[rows, bi] - c[rows, ai]
            return s_in if inside else c[:, -1] - s_in
        out["in_sum"][st:ed] = seg(h0[None] - (Po[st:ed, :, None] * H(np.clip(
            a_in[st:ed, :, None] * p[None, None], 0.0, 1.0))).sum(1), True)
        out["out_sum"][st:ed] = seg(h0[None] - (Po[st:ed, :, None] * H(np.clip(
            a_out[st:ed, :, None] * p[None, None], 0.0, 1.0))).sum(1), False)
        out["loc_sum"][st:ed] = seg(hr[None] - (P1[st:ed, :, None] * H(np.clip(
            a_loc[st:ed, :, None] * rr[None, None], 0.0, 1.0))).sum(1), True)
    not_root = ~((a == 0) & (b == T))
    out["out_sum"] = np.where(not_root, out["out_sum"], 0.0)
    out["I_G"] = _ent(Po) - (1.0 - pG) * _ent(po[:, 0]) - pG * _ent(P1)
    out["I_z"] = _ent(P1) - (1.0 - mm) * _ent(po[:, 1]) - mm * _ent(po[:, 2])
    out.update(L=L, L_out=L_out, a=a, b=b, not_root=not_root)
    if r is not None:
        out["halt_in"] = out["in_sum"] / L * (1.0 + (L - 1.0) * r)
        out["halt_out"] = out["out_sum"] / L_out * (1.0 + (L_out - 1.0) * r)
        out["halt"] = out["halt_in"] + out["halt_out"]
    return out


def halt_score(x, r):
    return cpolicy._frame_eig_chain(x.asker.po_s[x.cand], x.vt.tr, x.nodes, x.p, x.pG, x.mm, r)


HALT = {"order": "frame_eig_chain", "plan": "wave"}


# ------------------------------------------------------------------ baselines (the controls' definitions)
@reg("halt")
def _halt(ctx, K):
    return {"kw": dict(HALT)}


@reg("oneshot")
def _oneshot(ctx, K):
    return {"kw": {"plan": "wave", "order": RC.OneShot(ctx.r)}}


@reg("uniform", anytime=False)
def _uniform(ctx, K):
    allowed = {v: RC.uniform_nodes(ctx.cp.store.T[v], K, False) for v in ctx.cp.vids}
    return {"kw": {"order": "frame_eig_chain", "plan": None}, "per_video": {"allowed": allowed}}


# ------------------------------------------------------------------ diagnosis: recording, probes, oracles (labels)
@reg("halt_rec")
def _halt_rec(ctx, K):
    """HALT with a record of the chosen question's score parts at every step (diagnosis E)."""
    def order(x):
        t = terms(x, ctx.r)
        e = halt_score(x, ctx.r)
        assert np.allclose(e, t["halt"], rtol=1e-9, atol=1e-12)
        j = int(np.argmax(e))
        ctx.rec.append((x.vid, x.step, x.T, float(x.pG), float(x.mm[j]), float(t["L"][j]), float(t["halt_in"][j]),
                        float(t["halt_out"][j]), float(t["I_G"][j]), float(t["I_z"][j]), float(t["in_sum"][j]),
                        float(t["out_sum"][j]), float(t["loc_sum"][j]), len(x.cand)))
        return e
    return {"kw": {"plan": "wave", "order": order}}


REC_COLS = ("step", "T", "pG", "m", "L", "halt_in", "halt_out", "I_G", "I_z", "in_sum", "out_sum", "loc_sum", "n_cand")


def _forest(T, B):
    if (T, B) not in _FORESTS:
        if len(_FORESTS) > 64:
            _FORESTS.clear()
        _FORESTS[(T, B)] = ctree.Forest([T] * B, T)
    return _FORESTS[(T, B)]


def realised(x, ctx):
    """(n_cand, T) the exact posterior after each candidate's cached answer is added to the answers read so far, and
    (n_cand,) P(G = 1). Reads answers that were not asked: diagnosis only."""
    T, tr, off = x.T, x.vt.tr, x.off
    nn = len(tr["a"])
    s, g = x.S[x.b, :T], x.G[x.b]
    A3v = x.A3[off:off + nn]
    phi = None if x.PHI is None else x.PHI[off:off + nn]
    n = len(x.cand)
    ll = np.zeros((n, 3))
    ans = ctx.cp.answers[x.vid]
    for i, node in enumerate(x.nodes):
        o = ans.get((int(tr["a"][node]), int(tr["b"][node])))
        if o is not None:
            ll[i] = x.asker.loglik(int(node), o)
    post, pg = np.empty((n, T)), np.empty(n)
    per = max(1, MAX_NODES // nn)
    for st in range(0, n, per):
        B = min(per, n - st)
        A3 = A3v.repeat(B, 1)
        rows = torch.as_tensor(np.arange(B) * nn + x.nodes[st:st + B])
        A3[rows] = torch.as_tensor(ll[st:st + B], dtype=torch.float64)
        pG_, _, pp = ctree.marginals(_forest(T, B), s[None].expand(B, T).contiguous(), g.expand(B).contiguous(), A3,
                                     x.chain, None if phi is None else phi.repeat(B))
        post[st:st + B], pg[st:st + B] = pp.numpy(), pG_.numpy()
    return post, pg


def loglik_labels(post, y):
    """(n,) sum over seconds of the log-likelihood of the labels under each row of post (clipped to [1e-6, 1-1e-6])."""
    q = np.clip(post, 1e-6, 1.0 - 1e-6)
    return (y[None] * np.log(q) + (1.0 - y[None]) * np.log1p(-q)).sum(1)


def auc_rows(post, y):
    """(n,) ROC-AUC of each row of post against y (rank formula, average ranks for ties); nan if y has one class."""
    n1 = float(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.full(len(post), np.nan)
    rk = rankdata(post, axis=1)
    return (rk[:, y > 0].sum(1) - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def _gt(ctx, vid):
    return np.asarray(ctx.cp.gt[vid], dtype=np.float64)


def _oracle(ctx, mode, plan):
    def order(x):
        y = _gt(ctx, x.vid)
        post, _ = realised(x, ctx)
        ll = loglik_labels(post, y)
        if mode == "ll":
            return ll
        auc = auc_rows(post, y)                   # mode "auc": within-video AUC first, label log-likelihood for ties
        if np.isnan(auc).all():                   # and for videos with one class of seconds
            return ll
        return auc + 1e-9 * (ll - ll.max()) / max(1.0, float(np.ptp(ll)))
    return {"kw": {"plan": plan, "order": order}, "max_calls": 8}


@reg("oracle_ll", labels=True)
def _oracle_ll(ctx, K):
    """Greedy on the realised label log-likelihood: at every step the unasked node whose cached answer gives the
    posterior with the largest log-likelihood of the per-second labels. Knows labels AND unasked answers: an optimistic
    bound on what any choice of 8 of these answers can give (greedy, so not the exact best set)."""
    return _oracle(ctx, "ll", None)


@reg("oracle_auc", labels=True)
def _oracle_auc(ctx, K):
    """As oracle_ll with the realised within-video AUC as the objective in videos with both classes of seconds."""
    return _oracle(ctx, "auc", None)


@reg("oracle_ll_wave", labels=True)
def _oracle_ll_wave(ctx, K):
    return _oracle(ctx, "ll", "wave")


def state_design(x, ctx):
    """Clairvoyant design value of each candidate: expected label log-likelihood after its answer, the answer drawn
    from the answer model under the node's TRUE state (labels known, answers not), with HALT's closed-form update
    (inside exact, outside through P(G = 1))."""
    y = _gt(ctx, x.vid)
    po = x.asker.po_s[x.cand]
    tr, nodes = x.vt.tr, x.nodes
    p = np.asarray(x.p, dtype=np.float64)
    pG, mm = float(x.pG), x.mm
    P1 = (1.0 - mm)[:, None] * po[:, 1] + mm[:, None] * po[:, 2]
    Poc = np.clip((1.0 - pG) * po[:, 0] + pG * P1, 1e-300, None)
    a_in, a_out = po[:, 2] / Poc, P1 / Poc
    a, b = tr["a"][nodes].astype(np.int64), tr["b"][nodes].astype(np.int64)
    cy = np.concatenate([[0.0], np.cumsum(y)])
    pos_video = ctx.cp.labels[x.vid] == 1
    state = np.where((cy[b] - cy[a]) > 0, 2, 1) if pos_video else np.zeros(len(nodes), dtype=np.int64)
    Pt = po[np.arange(len(nodes)), state]                              # (n, O) answer distribution under the truth
    val = np.empty(len(nodes))
    for st in range(0, len(nodes), 64):
        ed = min(st + 64, len(nodes))
        rows = np.arange(ed - st)

        def lab_ll(alpha):
            q = np.clip(alpha[st:ed, :, None] * p[None, None], 1e-6, 1.0 - 1e-6)
            m = (Pt[st:ed, :, None] * (y[None, None] * np.log(q) + (1.0 - y[None, None]) * np.log1p(-q))).sum(1)
            return np.concatenate([np.zeros((ed - st, 1)), np.cumsum(m, axis=1)], axis=1)
        ci, co = lab_ll(a_in), lab_ll(a_out)
        val[st:ed] = (ci[rows, b[st:ed]] - ci[rows, a[st:ed]]) + co[:, -1] - (co[rows, b[st:ed]] - co[rows, a[st:ed]])
    return val


@reg("oracle_state", labels=True)
def _oracle_state(ctx, K):
    """Greedy clairvoyant design: knows the labels (hence every node's true state) but not the answers; asks the node
    with the largest expected label log-likelihood (state_design), then reads the real answer."""
    return {"kw": {"plan": None, "order": lambda x: state_design(x, ctx)}, "max_calls": 16}


@reg("oracle_state_wave", labels=True)
def _oracle_state_wave(ctx, K):
    return {"kw": {"plan": "wave", "order": lambda x: state_design(x, ctx)}, "max_calls": 16}


@reg("halt_probe", labels=True)
def _halt_probe(ctx, K):
    """HALT's trajectory; at every step the realised label gains of ALL candidates are computed and compared with
    HALT's score (diagnosis: does the score predict the realised gain, and how far is HALT's choice from the best)."""
    def order(x):
        e = halt_score(x, ctx.r)
        y = _gt(ctx, x.vid)
        post, pg = realised(x, ctx)
        ll0 = float(loglik_labels(np.asarray(x.p, dtype=np.float64)[None], y)[0])
        g = loglik_labels(post, y) - ll0
        j = int(np.argmax(e))
        rho = float(spearmanr(e, g)[0]) if len(e) >= 3 and np.ptp(e) > 0 and np.ptp(g) > 0 else np.nan
        auc0 = float(auc_rows(np.asarray(x.p, dtype=np.float64)[None], y)[0])
        ga = auc_rows(post, y) - auc0
        ctx.rec.append((x.vid, x.step, x.T, int(ctx.cp.labels[x.vid]), len(e), rho, float(g[j]), float(g.max()),
                        float(g.mean()), float((g > 0).mean()), float(ga[j]), float(np.nanmax(ga)) if not np.isnan(
                            ga).all() else np.nan, float(np.nanmean(ga)) if not np.isnan(ga).all() else np.nan,
                        float(abs(np.log(pg[j] / (1 - pg[j]) + 1e-300) - np.log(x.pG / (1 - x.pG) + 1e-300)))))
        return e
    return {"kw": {"plan": "wave", "order": order}, "max_calls": 8}


PROBE_COLS = ("step", "T", "label", "n_cand", "spearman", "gain_chosen", "gain_best", "gain_mean", "share_helping",
              "dauc_chosen", "dauc_best", "dauc_mean", "abs_dlogit_pG")
