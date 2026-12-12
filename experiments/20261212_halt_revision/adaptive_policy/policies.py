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
        self.cache, self.val = {}, None            # trajectories and the validation split (reallocation policies)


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


EMP_EDGES = np.asarray([8, 16, 32, 64])


def empirical_tables(ctx):
    """(length bucket, true state, answer level) relative frequencies of the cached TEST answers given the node's
    true state from the labels (0: non-hateful video, 1: hateful video and hate-free node, 2: node with hate);
    add-one smoothing. Diagnosis only."""
    cp = ctx.cp
    O = qtree.N_LEV
    cnt = np.ones((len(EMP_EDGES) + 1, 3, O))
    for v in cp.vids:
        cy = np.concatenate([[0.0], np.cumsum(_gt(ctx, v))])
        for (a, b), o in cp.answers[v].items():
            if o is None or b - a < qtree.F_FRAMES or b > cp.store.T[v]:
                continue
            st = 0 if cp.labels[v] != 1 else (2 if cy[b] - cy[a] > 0 else 1)
            cnt[int(np.searchsorted(EMP_EDGES, b - a, side="right")), st, int(np.asarray(o)[0])] += 1
    return cnt / cnt.sum(-1, keepdims=True)


def state_design(x, ctx, emp=None):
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
    if emp is not None:                          # empirical distribution of the real answers given the true state
        Pt = emp[np.searchsorted(EMP_EDGES, b - a, side="right"), state]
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


@reg("oracle_state_emp", labels=True)
def _oracle_state_emp(ctx, K):
    """oracle_state_wave with the answers expected from the empirical test distribution given the true state (three
    states, by node length) instead of the checkpoint's answer table: what a correct answer model would let a
    label-knowing designer reach. The posterior still uses the checkpoint's table."""
    emp = empirical_tables(ctx)
    return {"kw": {"plan": "wave", "order": lambda x: state_design(x, ctx, emp)}, "max_calls": 16}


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


# ====================================================================== Phase 2 candidates (no labels)
def _neff(L, r):
    return 1.0 + (L - 1.0) * r


def _util(kind):
    """Utilities that separate the video-state information I(o; G) from the localisation information given G = 1
    (loc_sum: expected entropy reduction of r_t = P(y_t = 1 | G = 1, answers) over the node's seconds)."""
    def f(t, x, r):
        T, pG = float(x.T), float(x.pG)
        if kind == "state":                       # video-state information only
            return t["I_G"]
        if kind == "loc_sum":                     # localisation only, plain sum over the node's seconds
            return t["loc_sum"]
        if kind == "loc_neff":                    # localisation only, chain-effective count
            return t["loc_sum"] / t["L"] * _neff(t["L"], r)
        if kind == "sep_sum":                     # state information counted once per second + localisation sum
            return t["I_G"] * T + pG * t["loc_sum"]
        if kind == "sep_neff":
            return t["I_G"] * _neff(T, r) + pG * t["loc_sum"] / t["L"] * _neff(t["L"], r)
        if kind == "halt_sum":                    # HALT's per-second entropies, plain sum (controls: count_length)
            return t["in_sum"] + t["out_sum"]
        raise ValueError(kind)
    return f


def _reg_util(kind, plan):
    name = f"u_{kind}" + ("" if plan == "wave" else f"_{plan or 'greedy'}")

    @reg(name, anytime=plan != "disjoint")
    def _f(ctx, K, kind=kind, plan=plan):
        u = _util(kind)
        return {"kw": {"plan": plan, "order": lambda x: u(terms(x), x, ctx.r)}}


for _k in ("state", "loc_sum", "loc_neff", "sep_sum", "sep_neff", "halt_sum"):
    _reg_util(_k, "wave")
for _k in ("loc_sum", "sep_sum", "halt_sum"):
    _reg_util(_k, "disjoint")


@reg("halt_plan", anytime=False)
def _halt_plan(ctx, K):
    """Non-myopic, budget-aware: HALT's score with cpolicy's plan="disjoint" (before every call the remaining calls are
    planned as the pairwise disjoint nodes with the largest total score under the current posterior)."""
    return {"kw": {"order": "frame_eig_chain", "plan": "disjoint"}}


@reg("cover_halt", anytime=False)
def _cover_halt(ctx, K):
    """Budget-aware exact cover: the K questions are pairwise disjoint nodes that together cover the video, chosen
    one at a time by HALT's score with the posterior updated after every answer (cpolicy cover="plain")."""
    return {"kw": {"order": "frame_eig_chain", "plan": None, "cover": "plain"}}


@reg("cover_loc", anytime=False)
def _cover_loc(ctx, K):
    u = _util("loc_sum")
    return {"kw": {"order": lambda x: u(terms(x), x, ctx.r), "plan": None, "cover": "plain"}}


@reg("halfcover", anytime=False)
def _halfcover(ctx, K):
    """Coverage then refinement: the K / 2 equal windows first (cpolicy first=), then HALT on everything."""
    first = {v: RC.uniform_nodes(ctx.cp.store.T[v], K // 2, False) for v in ctx.cp.vids}
    return {"kw": dict(HALT), "per_video": {"first": first}}


@reg("switch_prior", anytime=False)
def _switch_prior(ctx, K):
    """Per-video schedule from the prior: videos with prior P(G = 1) >= 1/2 get the K equal windows (localisation),
    the others HALT (video state)."""
    cp = ctx.cp
    r0 = C.run_policy(cp, ctx.loaded, cp.vids, 0, "cpu", **HALT)
    first = {v: (RC.uniform_nodes(cp.store.T[v], K, False) if r0[v]["p_G"][0] >= 0.5 else []) for v in cp.vids}
    return {"kw": dict(HALT), "per_video": {"first": first},
            "info": {"share_uniform": float(np.mean([len(f) > 0 for f in first.values()]))}}


class SwitchPost:
    """Per-video schedule from the posterior: HALT for the first n0 calls; then, if P(G = 1 | answers) >= 1/2, the
    remaining calls go to the equal windows of the deepest uniform level the remaining budget can cover
    (2^d <= K - n0), chosen among them by HALT's score; otherwise HALT continues."""

    def __init__(self, ctx, K, n0):
        self.ctx, self.K, self.n0, self.mode = ctx, K, n0, {}

    def __call__(self, x):
        e = halt_score(x, self.ctx.r)
        if x.step < self.n0:
            return e
        if x.vid not in self.mode:
            left = self.K - self.n0
            self.mode[x.vid] = (set(RC.uniform_nodes(x.T, 2 ** int(np.log2(left)), False))
                                if x.pG >= 0.5 and left >= 2 else None)
        nodes = self.mode[x.vid]
        if nodes:
            ok = np.isin(x.nodes, np.asarray(sorted(nodes)))
            if ok.any():
                return np.where(ok, e, -np.inf)
        return e


@reg("switch_post1", anytime=False)
def _switch_post1(ctx, K):
    return {"kw": {"plan": "wave", "order": SwitchPost(ctx, K, 1)}}


@reg("switch_post2", anytime=False)
def _switch_post2(ctx, K):
    return {"kw": {"plan": "wave", "order": SwitchPost(ctx, K, 2)}}


class Look2:
    """Two-step lookahead on the M best candidates by HALT's score: value(n) = score(n) + sum_o P(o | answers) x the
    best HALT score of the next question under the exact posterior with (n, o) added (one exact inference per
    candidate and answer bin). Next-step candidates: the current ones without n and the nodes nested with n."""

    def __init__(self, ctx, M=4):
        self.ctx, self.M = ctx, M

    def __call__(self, x):
        r = self.ctx.r
        e = halt_score(x, r)
        if len(e) <= 1:
            return e
        top = np.argsort(-e, kind="stable")[:self.M]
        T, tr, off = x.T, x.vt.tr, x.off
        nn = len(tr["a"])
        s, g = x.S[x.b, :T], x.G[x.b]
        A3v = x.A3[off:off + nn]
        phi = None if x.PHI is None else x.PHI[off:off + nn]
        table = x.asker.table[x.cand[top]]
        O = table.shape[2]
        Po = np.einsum("ns,nso->no", x.w[top], x.asker.po_s[x.cand[top]])
        B = len(top) * O
        k = np.arange(B)
        ii, oo = k // O, k % O
        A3 = A3v.repeat(B, 1)
        A3[torch.as_tensor(k * nn + x.nodes[top][ii])] = torch.as_tensor(table[ii, :, oo], dtype=torch.float64)
        pG2, m2, p2 = ctree.marginals(_forest(T, B), s[None].expand(B, T).contiguous(), g.expand(B).contiguous(), A3,
                                      x.chain, None if phi is None else phi.repeat(B))
        pG2, m2, p2 = pG2.numpy(), m2.numpy().reshape(B, nn), p2.numpy()
        qa, qb = tr["a"][x.nodes], tr["b"][x.nodes]
        fut = np.zeros(len(top))
        for i, c in enumerate(top):
            keep = ~(((qa[c] <= qa) & (qb <= qb[c])) | ((qa <= qa[c]) & (qb[c] <= qb)))
            if not keep.any():
                continue
            cand2, nodes2 = x.cand[keep], x.nodes[keep]
            for o in range(O):
                j = i * O + o
                e2 = cpolicy._frame_eig_chain(x.asker.po_s[cand2], tr, nodes2, p2[j, :T], float(pG2[j]),
                                              m2[j][nodes2], r)
                fut[i] += Po[i, o] * float(e2.max())
        out = np.full(len(e), -np.inf)
        out[top] = e[top] + fut
        return out


@reg("look2")
def _look2(ctx, K):
    return {"kw": {"plan": "wave", "order": Look2(ctx, 4)}, "max_calls": 8}


# ---------------------------------------------------------------- inference-side discount (m1: kish weights)
def _kish(x):
    def _cover(a, b, T):
        c = np.zeros(T + 1)
        np.add.at(c, a, 1.0)
        np.add.at(c, b, -1.0)
        return np.cumsum(c)[:T]

    def w(a, b, wave, T):                        # m1/stage_a.py make_weight("kish:x"): 1 / (1 + (m - 1) x), m = mean
        cs = np.concatenate([[0.0], np.cumsum(_cover(a, b, T))])     # number of asked nodes covering the node's seconds
        return 1.0 / (1.0 + ((cs[b] - cs[a]) / np.maximum(b - a, 1) - 1.0) * x)
    return w


@reg("halt_kish")
def _halt_kish(ctx, K):
    return {"kw": dict(HALT, ll_weight=_kish(0.5), ll_weight_scope="all")}


@reg("oneshot_kish")
def _oneshot_kish(ctx, K):
    return {"kw": {"plan": "wave", "order": RC.OneShot(ctx.r), "ll_weight": _kish(0.5), "ll_weight_scope": "all"}}


# ---------------------------------------------------------------- calls reallocated across videos (same mean budget)
CAP = 32


def _traj(ctx, name, split):
    """Cached trajectory of an anytime policy to CAP calls on the test split or on the validation split (the
    validation split only to fix the label-free stopping threshold)."""
    key = (name, split)
    if key not in ctx.cache:
        if split == "val" and ctx.val is None:
            vcp = C.Corpus(ctx.cp.corpus, "val")
            ctx.val = (vcp, vcp.load(ctx.trial, "cpu"))
        cp, loaded = (ctx.cp, ctx.loaded) if split == "test" else ctx.val
        ctx.cache[key] = C.run_policy(cp, loaded, cp.vids, CAP, "cpu", **REG[name][2](ctx, CAP)["kw"])
    return ctx.cache[key]


def _stop(ctx, K, name):
    """Stop a video when the best remaining question's score falls below tau; tau = the smallest threshold whose mean
    number of calls over the VALIDATION videos is <= K (qtl.policy.calibrate; no labels). Per-video calls then vary
    between 0 and min(2K, CAP); the test mean is reported, not forced to K."""
    from qtl import policy as qpolicy
    cap = min(2 * K, CAP)
    val = _traj(ctx, name, "val")
    tau, vmean = qpolicy.calibrate([r["eig"][:cap] for r in val.values()], K)
    test = _traj(ctx, name, "test")
    runs = {}
    for v, r in test.items():
        k = min(qpolicy.stop_calls(r["eig"][:cap], tau), len(r["asked"]))
        runs[v] = {"scores": r["scores"][:k + 1], "asked": r["asked"][:k], "p_G": r["p_G"][:k + 1]}
    return {"runs": runs, "eval_B": cap, "info": {"tau": tau, "val_mean_calls": vmean, "cap": cap}}


@reg("halt_stop", anytime=False)
def _halt_stop(ctx, K):
    return _stop(ctx, K, "halt")


@reg("oneshot_stop", anytime=False)
def _oneshot_stop(ctx, K):
    return _stop(ctx, K, "oneshot")


# ---------------------------------------------------------------- label-aware partition (diagnosis, labels)
@reg("oracle_part", anytime=False, labels=True)
def _oracle_part(ctx, K):
    """Where-to-look oracle that does not read answers: in hateful videos the K pairwise disjoint queryable nodes
    with the largest total of L_n |2 f_n - 1| (f_n = hateful share of the node's seconds; exact dynamic programme
    cpolicy._plan_disjoint), i.e. the windows that cover as much of the video as possible with label-pure windows
    (window borders on the label borders); then the real answers and the exact posterior. Non-hateful videos: HALT.
    The reference for any policy that adapts the resolution of a partition to the video."""
    cp = ctx.cp
    first = {}
    for v in cp.vids:
        first[v] = []
        if v not in cp.hate:
            continue
        tr = qtree.tree(cp.store.T[v])
        q = np.where(tr["queryable"])[0]
        if len(q) == 0:
            continue
        cy = np.concatenate([[0.0], np.cumsum(_gt(ctx, v))])
        L = (tr["b"][q] - tr["a"][q]).astype(np.float64)
        f = (cy[tr["b"][q]] - cy[tr["a"][q]]) / L
        sel = cpolicy._plan_disjoint(tr, q, np.arange(len(q)), L * np.abs(2.0 * f - 1.0), K)
        first[v] = [int(n) for n in q[sel]]
    return {"kw": dict(HALT), "per_video": {"first": first}}


# ---------------------------------------------------------------- round 2
def _reg_pow(gamma):
    @reg(f"u_pow{int(round(100 * gamma))}")
    def _f(ctx, K, gamma=gamma):
        """HALT's per-second entropy reductions with the count L^gamma (gamma = 0: mean, 1: sum; HALT's chain count
        1 + (L - 1) r lies between)."""
        def order(x):
            t = terms(x)
            return t["in_sum"] / t["L"] * t["L"] ** gamma + t["out_sum"] / t["L_out"] * t["L_out"] ** gamma
        return {"kw": {"plan": "wave", "order": order}}


for _g in (0.5, 0.75):
    _reg_pow(_g)


@reg("spread_wave")
def _spread_wave(ctx, K):
    """Expected ranking gain (cpolicy order="spread": video pairs + P(G = 1) x within-video pairs) with the wave plan."""
    return {"kw": {"order": "spread", "plan": "wave"}}


@reg("switch_post3", anytime=False)
def _switch_post3(ctx, K):
    return {"kw": {"plan": "wave", "order": SwitchPost(ctx, K, 3)}}
