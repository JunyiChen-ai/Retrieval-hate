"""Learned value of a query (README.md): shared pieces. Same experiment as ../controls and ../adaptive_policy, whose
checkpoint loading, batched cpolicy.run_batch, evaluation (hc.frame_metrics, scores rounded to 6 decimals), baselines
(halt, oneshot, uniform) and score storage are imported, not copied. src/qtl/cpolicy.py is not changed: every policy
here is a callable `order` of cpolicy.run_batch(plan="wave").

Contents: Corp (a split of a corpus, also the training split, which has no per-second labels); lookahead (the exact
posterior after each candidate's cached answer); references and label-free targets; Feat (state / candidate features,
no labels, no unasked answers); Probe (callable order that records rows and follows a behaviour); Scorer."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adaptive_policy"))
import ap_common as A                                                 # noqa: E402  (puts ../controls on the path)
from ap_common import C, RC, cpolicy, ctree, qtree                    # noqa: E402,F401
import policies as P                                                  # noqa: E402

OUT = C.ROOT / "runs/20261212_halt_revision/learned_value"
KS = (4, 8, 16, 32)
REC_CALLS = 16                                                        # calls of the recording and oracle runs
TRAIN_MAX_VIDEOS = 1000                                               # training videos per corpus used for rows
TARGETS = ("ref_kish", "ref_fine", "ref_rank", "held_all", "held_fine", "vid", "held_vid")
COMPOSITE = {"vid_rank": ("vid", "ref_rank")}                         # sum of the parts, each standardised within the set
REAL = ("dll", "dauc")                                                # realised gains (per-second labels; diagnosis)
EPS = 1e-6


class Corp(C.Corpus):
    """C.Corpus for any split. The training split has no per-second labels (gt = {}); at most max_videos of its
    videos are used (fixed random subset, the same for every checkpoint)."""

    def __init__(self, corpus, split="test", max_videos=None):
        self.corpus, self.split = corpus, split
        self.labels, ids, gt, _ = C.hc.load_fixed_cohort(corpus)
        self.ids = ids
        C.qdata.configure_source("soft_both", 8)
        self.answers, _ = C.qdata.load_answers(corpus, "soft_both")
        vids = [v for v in ids[split] if self.answers.get(v)]
        if max_videos and len(vids) > max_videos:
            keep = np.sort(np.random.default_rng(20261213).choice(len(vids), max_videos, replace=False))
            vids = [vids[i] for i in keep]
        self.vids = vids
        self.gt = gt.get(split, {})
        self.hate = {v for v in self.vids if self.labels[v] == 1}
        self.store = C.qdata.Store(corpus, self.vids, ["bert"])


# ------------------------------------------------------------------------------------------ exact one-step lookahead
def lookahead(x, answers_v):
    """For every candidate of the step: the exact posterior after its cached answer is added to the answers read so
    far. Returns post (n, T), pg (n,), m (n, nodes of the video) = P(z = 1 | G = 1, answers). Reads answers that were
    not asked: used for targets on training videos and for diagnosis, never by a learned policy at test time."""
    T, tr, off = x.T, x.vt.tr, x.off
    nn = len(tr["a"])
    s, g = x.S[x.b, :T], x.G[x.b]
    A3v = x.A3[off:off + nn]
    phi = None if x.PHI is None else x.PHI[off:off + nn]
    n = len(x.cand)
    ll = np.zeros((n, 3))
    for i, node in enumerate(x.nodes):
        o = answers_v.get((int(tr["a"][node]), int(tr["b"][node])))
        if o is not None:
            ll[i] = x.asker.loglik(int(node), o)
    post, pg, mm = np.empty((n, T)), np.empty(n), np.empty((n, nn))
    per = max(1, P.MAX_NODES // nn)
    for st in range(0, n, per):
        B = min(per, n - st)
        A3 = A3v.repeat(B, 1)
        rows = torch.as_tensor(np.arange(B) * nn + x.nodes[st:st + B])
        A3[rows] = torch.as_tensor(ll[st:st + B], dtype=torch.float64)
        pG_, m_, pp = ctree.marginals(P._forest(T, B), s[None].expand(B, T).contiguous(), g.expand(B).contiguous(),
                                      A3, x.chain, None if phi is None else phi.repeat(B))
        post[st:st + B], pg[st:st + B] = pp.numpy()[:, :T], pG_.numpy()
        mm[st:st + B] = m_.numpy().reshape(B, nn)
    return post, pg, mm


def fine_cover(T):
    """Node ids of the finest disjoint cover: the deepest tree depth whose nodes are all queryable."""
    return np.asarray(RC.uniform_nodes(T, 1024, False), dtype=np.int64)


class VideoRef:
    """Per-video quantities that need ALL cached answers of the video (label-free): the two reference posteriors and
    the probability of every queryable node's cached answer under each node state."""

    def __init__(self, x, answers_v):
        T, tr, off = x.T, x.vt.tr, x.off
        nn = len(tr["a"])
        q = x.asker.q
        s, g = x.S[x.b, :T], x.G[x.b]
        phi = None if x.PHI is None else x.PHI[off:off + nn]
        ll = np.zeros((len(q), 3))
        for i, node in enumerate(q):
            o = answers_v.get((int(tr["a"][node]), int(tr["b"][node])))
            if o is not None:
                ll[i] = x.asker.loglik(int(node), o)
        self.po_obs = np.exp(ll)                                       # (nq, 3) P(cached answer | state)
        self.fine = np.isin(q, fine_cover(T))                          # (nq,) node belongs to the finest cover
        a, b = tr["a"][q].astype(np.int64), tr["b"][q].astype(np.int64)

        def infer(rows, sel):
            A3 = torch.zeros(nn, 3, dtype=torch.float64)
            A3[torch.as_tensor(q[sel])] = torch.as_tensor(rows, dtype=torch.float64)
            _, _, p = ctree.marginals(P._forest(T, 1), s[None].contiguous(), g.reshape(1), A3, x.chain, phi)
            return p.numpy()[0, :T]
        allq = np.ones(len(q), dtype=bool)
        w = P._kish(0.5)(a, b, None, T)                                # m1's kish:0.5 over all answers of the video
        self.q_kish = infer(ll * w[:, None], allq)
        self.q_fine = infer(ll[self.fine], self.fine)


def _ce(q, p):
    """sum over seconds of q log p + (1 - q) log(1 - p); p (..., T)."""
    p = np.clip(p, EPS, 1.0 - EPS)
    return (q * np.log(p) + (1.0 - q) * np.log1p(-p)).sum(-1)


def _spearman_rows(P_, q):
    rq = rankdata(q)
    rq = rq - rq.mean()
    R = rankdata(P_, axis=-1)
    R = R - R.mean(-1, keepdims=True)
    den = np.sqrt((R * R).sum(-1) * (rq * rq).sum())
    return np.where(den > 0, (R * rq).sum(-1) / np.maximum(den, 1e-300), 0.0)


def asked_nodes(x):
    """Node ids of the video whose answer has been read (their log-likelihood row is non-zero)."""
    nn = len(x.vt.tr["a"])
    A3v = x.A3[x.off:x.off + nn].numpy()
    return np.where(np.abs(A3v).sum(1) > 0)[0], A3v


def targets(x, ref, post, pg, mm, label):
    """Label-free values of every candidate (README section 0, step 2). label: the video-level label (used by `vid`
    only). Returns {name: (n,)}."""
    p = np.asarray(x.p, dtype=np.float64)
    pG = float(x.pG)
    q = x.asker.q
    out = {"ref_kish": _ce(ref.q_kish, post) - _ce(ref.q_kish, p),
           "ref_fine": _ce(ref.q_fine, post) - _ce(ref.q_fine, p),
           "ref_rank": _spearman_rows(post, ref.q_kish) - _spearman_rows(p[None], ref.q_kish)[0]}
    asked, _ = asked_nodes(x)
    po = ref.po_obs

    def lp(pg_, m_):                                                   # log predictive probability of cached answers
        return np.log(np.clip((1.0 - pg_) * po[:, 0] + pg_ * ((1.0 - m_) * po[:, 1] + m_ * po[:, 2]), 1e-300, None))
    m_now = np.asarray(x.m_all[x.off + q], dtype=np.float64)
    d = lp(pg[:, None], mm[:, q]) - lp(pG, m_now)[None]                # (n, nq)
    held = (~np.isin(q, asked))[None] & (q[None] != x.nodes[:, None])
    out["held_all"] = (d * held).sum(1) / np.maximum(held.sum(1), 1)
    out["held_fine"] = (d * (held & ref.fine[None])).sum(1)
    c0, c1 = np.clip(pG, EPS, 1 - EPS), np.clip(pg, EPS, 1 - EPS)
    out["vid"] = np.log(c1 / c0) if label == 1 else np.log((1.0 - c1) / (1.0 - c0))
    out["held_vid"] = out["held_fine"] + out["vid"]
    return out


def zset(v):
    """Standardised within one candidate set."""
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / (v.std() + 1e-9)


def composite(name, tg):
    return sum(zset(tg[k]) for k in COMPOSITE[name])


def real_gains(x, post, y):
    """Realised gains against the per-second labels (diagnosis): label log-likelihood and within-video AUC."""
    p = np.asarray(x.p, dtype=np.float64)[None]
    return {"dll": P.loglik_labels(post, y) - P.loglik_labels(p, y)[0],
            "dauc": P.auc_rows(post, y) - P.auc_rows(p, y)[0]}


# ------------------------------------------------------------------------------------------ features (no labels)
FEATS = ("step", "n_cand", "logT", "pG", "logit_pG", "pG0", "p_mean", "h_mean",
         "n_asked", "llr_mean", "llr_std", "llr_max", "llr_min", "cov_frac", "cov_mean",
         "logL", "L_frac", "depth", "centre", "m", "m0", "m_rel", "p_in", "p_out", "p_in_std", "h_in", "p0_in",
         "r_in", "dp_in", "cov_in_frac", "cov_in_mean",
         "n_anc", "anc_llr", "anc_logratio", "par_asked", "par_llr", "sib_asked", "sib_llr", "n_desc", "desc_llr",
         "desc_len_frac", "n_disj", "disj_llr",
         "kl20", "exp_llr",
         "halt", "halt_in", "halt_out", "I_G", "I_z", "in_mean", "out_mean", "loc_mean", "halt_rel", "halt_rank")


def _logit(v):
    v = np.clip(v, EPS, 1.0 - EPS)
    return np.log(v) - np.log1p(-v)


class Feat:
    """Features of every candidate of a step from the state only: prior and posterior, node geometry, answers read so
    far (recovered from the log-likelihood rows), HALT's score parts. One instance per run (keeps the step-0 state)."""

    def __init__(self, r):
        self.r, self.prior = r, {}

    def __call__(self, x):
        tr, T, off, nodes = x.vt.tr, x.T, x.off, x.nodes
        nn, n = len(tr["a"]), len(x.nodes)
        p = np.asarray(x.p, dtype=np.float64)
        pG = float(x.pG)
        m_all = np.asarray(x.m_all[off:off + nn], dtype=np.float64)
        if x.vid not in self.prior:
            assert x.step == 0, "the first call of a video must be its first step"
            self.prior[x.vid] = (pG, p.copy(), m_all.copy())
        pG0, p0, m0 = self.prior[x.vid]
        t = P.terms(x, self.r)
        a, b, L = t["a"], t["b"], t["L"]
        Lo = (T - (b - a)).astype(np.float64)
        asked, A3v = asked_nodes(x)
        aa, ab = tr["a"][asked], tr["b"][asked]
        llr = A3v[asked, 2] - A3v[asked, 0]
        na = len(asked)
        cov = np.zeros(T + 1)
        np.add.at(cov, aa, 1.0)
        np.add.at(cov, ab, -1.0)
        cov = np.cumsum(cov)[:T]
        h = P.H(p)

        def inout(v):
            cs = np.concatenate([[0.0], np.cumsum(v)])
            s_in = cs[b] - cs[a]
            return s_in / L, np.where(Lo > 0, (cs[-1] - s_in) / np.maximum(Lo, 1.0), 0.0)
        f = {k: np.zeros(n) for k in FEATS}
        f["step"] += x.step
        f["n_cand"] += n
        f["logT"] += np.log(T)
        f["pG"] += pG
        f["logit_pG"] += _logit(pG)
        f["pG0"] += pG0
        f["p_mean"] += p.mean()
        f["h_mean"] += h.mean()
        f["n_asked"] += na
        if na:
            f["llr_mean"] += llr.mean()
            f["llr_std"] += llr.std()
            f["llr_max"] += llr.max()
            f["llr_min"] += llr.min()
        f["cov_frac"] += (cov > 0).mean()
        f["cov_mean"] += cov.mean()
        f["logL"] = np.log(L)
        f["L_frac"] = L / T
        f["depth"] = tr["depth"][nodes].astype(np.float64)
        f["centre"] = (a + b) / (2.0 * T)
        f["m"] = np.asarray(x.mm, dtype=np.float64)
        f["m0"] = m0[nodes]
        f["m_rel"] = f["m"] - f["m"].mean()
        f["p_in"], f["p_out"] = inout(p)
        f["p_in_std"] = np.sqrt(np.maximum(inout(p * p)[0] - f["p_in"] ** 2, 0.0))
        f["h_in"] = inout(h)[0]
        f["p0_in"] = inout(p0)[0]
        f["r_in"] = f["p_in"] / max(pG, 1e-12)
        f["dp_in"] = f["p_in"] - f["p0_in"]
        f["cov_in_frac"] = inout((cov > 0).astype(np.float64))[0]
        f["cov_in_mean"] = inout(cov)[0]
        if na:
            la = (ab - aa).astype(np.float64)
            cont = (aa[None] <= a[:, None]) & (b[:, None] <= ab[None])       # asked node contains the candidate
            ins = (a[:, None] <= aa[None]) & (ab[None] <= b[:, None])        # asked node lies inside the candidate
            disj = ~(cont | ins)
            has = cont.any(1)
            j = np.where(cont, la[None], np.inf).argmin(1)                    # nearest asked ancestor
            f["n_anc"] = cont.sum(1).astype(np.float64)
            f["anc_llr"] = np.where(has, llr[j], 0.0)
            f["anc_logratio"] = np.where(has, np.log(la[j] / L), 0.0)
            par = tr["parent"][nodes]
            f["par_asked"] = (has & (asked[j] == par)).astype(np.float64)
            f["par_llr"] = np.where(f["par_asked"] > 0, llr[j], 0.0)
            full = np.full(nn + 1, np.nan)
            full[asked] = llr
            sib = np.where(par >= 0, tr["left"][np.maximum(par, 0)] + tr["right"][np.maximum(par, 0)] - nodes, nn)
            sl = full[sib]
            f["sib_asked"] = (~np.isnan(sl)).astype(np.float64)
            f["sib_llr"] = np.nan_to_num(sl)
            f["n_desc"] = ins.sum(1).astype(np.float64)
            f["desc_llr"] = (ins * llr[None]).sum(1) / np.maximum(ins.sum(1), 1)
            f["desc_len_frac"] = np.minimum((ins * la[None]).sum(1) / L, 1.0)
            f["n_disj"] = disj.sum(1).astype(np.float64)
            f["disj_llr"] = (disj * llr[None]).sum(1) / np.maximum(disj.sum(1), 1)
        po = x.asker.po_s[x.cand]
        lr = np.log(np.clip(po[:, 2], 1e-300, None)) - np.log(np.clip(po[:, 0], 1e-300, None))
        f["kl20"] = (po[:, 2] * lr).sum(1)
        f["exp_llr"] = (np.einsum("ns,nso->no", x.w, po) * lr).sum(1)
        for k in ("halt", "halt_in", "halt_out", "I_G", "I_z"):
            f[k] = t[k]
        f["in_mean"] = t["in_sum"] / L
        f["out_mean"] = t["out_sum"] / t["L_out"]
        f["loc_mean"] = t["loc_sum"] / L
        f["halt_rel"] = t["halt"] / max(float(np.abs(t["halt"]).max()), 1e-300)
        f["halt_rank"] = (rankdata(t["halt"]) - 1.0) / max(n - 1, 1)
        return np.stack([f[k] for k in FEATS], axis=1).astype(np.float32), t["halt"]


# ------------------------------------------------------------------------------------------ recording / oracle order
class Probe:
    """Callable order of cpolicy.run_batch. At every step of every video: features, exact lookahead with the cached
    answers, label-free targets, realised gains when per-second labels exist; rows are kept when rec is set. The
    question asked follows `behave`: "halt" (HALT's score), "random", a Scorer, a target name (answer-reading greedy
    on that label-free target) or "dll" (answer- and label-reading greedy on the label log-likelihood)."""

    def __init__(self, ctx, behave, rec=True, rng=None):
        self.ctx, self.behave, self.rec, self.rng = ctx, behave, rec, rng
        self.feat = Feat(ctx.r)
        self.refs, self.rows, self.group = {}, [], 0
        self.vidx = {v: i for i, v in enumerate(ctx.cp.vids)}

    def __call__(self, x):
        cp = self.ctx.cp
        ans = cp.answers[x.vid]
        if x.vid not in self.refs:
            self.refs[x.vid] = VideoRef(x, ans)
        F, halt = self.feat(x)
        post, pg, mm = lookahead(x, ans)
        tg = targets(x, self.refs[x.vid], post, pg, mm, int(cp.labels[x.vid]))
        n = len(x.cand)
        if x.vid in cp.gt:
            rl = real_gains(x, post, np.asarray(cp.gt[x.vid], dtype=np.float64))
        else:
            rl = {k: np.full(n, np.nan) for k in REAL}
        b = self.behave
        if b == "halt":
            e = halt
        elif b == "random":
            e = self.rng.random(n)
        elif isinstance(b, str):
            e = rl[b] if b in REAL else (composite(b, tg) if b in COMPOSITE else tg[b])
        else:
            e = b.predict(F)
        e = np.asarray(e, dtype=np.float64)
        if self.rec:
            meta = np.stack([np.full(n, self.group), np.full(n, self.vidx[x.vid]), np.full(n, x.step), x.nodes,
                             np.arange(n) == int(np.argmax(e)), np.full(n, x.T),
                             np.full(n, int(cp.labels[x.vid]))], axis=1).astype(np.int32)
            self.rows.append((meta, F, np.stack([tg[k] for k in TARGETS], 1).astype(np.float32),
                              np.stack([rl[k] for k in REAL], 1).astype(np.float32)))
            self.group += 1
        return e

    def arrays(self):
        return {"meta": np.concatenate([r[0] for r in self.rows]), "F": np.concatenate([r[1] for r in self.rows]),
                "TG": np.concatenate([r[2] for r in self.rows]), "RL": np.concatenate([r[3] for r in self.rows])}


META = ("group", "video", "step", "node", "chosen", "T", "label")


class Learned:
    """Callable order of the learned policy at test time: features of the state, then the scorer. No lookahead, no
    unasked answer, no label."""

    def __init__(self, ctx, scorer):
        self.feat, self.scorer = Feat(ctx.r), scorer

    def __call__(self, x):
        return np.asarray(self.scorer.predict(self.feat(x)[0]), dtype=np.float64)


# ------------------------------------------------------------------------------------------ scorer
def parse_variant(v):
    """<model>.<target>.<norm>.r<round>[.<rows>]: model gb | ridge; norm raw | z; round 1 (HALT + random rows) or 2
    (+ rows of the round-1 scorer's own trajectories)."""
    model, target, norm, rnd = v.split(".")[:4]
    assert model in ("gb", "ridge") and target in TARGETS + tuple(COMPOSITE) and norm in ("raw", "z") and rnd in ("r1", "r2"), v
    return model, target, norm, int(rnd[1])


def group_z(y, group, floor=0.05):
    """Target standardised within the candidate set of a step: (y - mean) / (sd + floor x median sd over sets);
    floor = None: the plain zset of every set (sd + 1e-9), as used for the composite targets."""
    _, inv = np.unique(group, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    mu = np.bincount(inv, weights=y) / cnt
    sd = np.sqrt(np.maximum(np.bincount(inv, weights=(y - mu[inv]) ** 2) / cnt, 0.0))
    if floor is None:
        return (y - mu[inv]) / (sd[inv] + 1e-9)
    return (y - mu[inv]) / (sd[inv] + floor * float(np.median(sd)) + 1e-12)


def fit_scorer(model, F, y):
    """Hyperparameters fixed before any fit (README section 3), the same on every corpus and checkpoint."""
    if model == "gb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        est = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=50,
                                            l2_regularization=1.0, random_state=0)
    else:
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        est = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return est.fit(F, y)
